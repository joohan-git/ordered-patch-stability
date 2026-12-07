from r2_common import *
import scipy.sparse as sp
import gc, itertools, threading
from types import SimpleNamespace
from computations.common.initial_stress import geometric_full
from computations.atlas.edge_center_atlas import TangentAtlas, sym_basis, volume_hessian, restricted, first_root
from computations.common.sparse_frames import InclusionFrame, batch_geo
from computations.common.condensed_factor import CondensedFactor
import computations.inclusions.soft_frame as SF
MANIFEST = PROJECT / 'r7_graph_manifest.json'
S = sym_basis(3)
BASIS = S.T.reshape(6, 3, 3)

def data_cco():
    g = next((x for x in read(MANIFEST)['graphs'] if x['name'] == 'cco'))
    return dict(name='cco', frac=np.array(g['fractional_nodes']), cn=np.array(g['CN']), edges=[(i, j, np.array(sh, int)) for i, j, sh in g['edges']], A=np.array(g['A']), sg=gemmi.find_spacegroup_by_name(g['setting']), lengths=g['lengths'])
SF.graph_data = lambda name: data_cco() if name == 'cco' else hydrate(graph(name))

class LeanFactor(CondensedFactor):

    def __init__(self, K, njoint, block):
        self.njoint = njoint
        self.block = block
        self.direct = None
        self.B = K[:njoint, njoint:].tocsr()
        D = K[njoint:, njoint:].tocoo()
        nblock = (K.shape[0] - njoint) // block
        assert np.all(D.row // block == D.col // block)
        blocks = np.zeros((nblock, block, block), dtype=K.dtype)
        blocks[D.row // block, D.row % block, D.col % block] = D.data
        self.Dinv = np.linalg.inv(blocks)
        self.internal_nnz = self.Dinv.size
        rows = (np.arange(nblock)[:, None, None] * block + np.arange(block)[None, :, None] + np.zeros((1, 1, block), int)).ravel()
        cols = (np.arange(nblock)[:, None, None] * block + np.arange(block)[None, None, :] + np.zeros((1, block, 1), int)).ravel()
        Di = sp.coo_matrix((self.Dinv.ravel(), (rows, cols)), shape=D.shape).tocsr()
        Di.eliminate_zeros()
        Schur = (K[:njoint, :njoint] - self.B @ Di @ self.B.T.conj()).tocsc()
        Schur.eliminate_zeros()
        self.factor = sla.splu(Schur, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
        self.L = SimpleNamespace(nnz=int(self.factor.nnz))
        self.U = SimpleNamespace(nnz=0)
SF.CondensedFactor = LeanFactor

def memory_guard(label, cap=6000000000):
    return (threading.Event(), [0])

def crystal(div=2):
    return ConsistentFrame('cco', 0.02, div, data_cco())

def response_basis(fr):
    relaxed = [fr.relaxed(e) for e in BASIS]
    C = np.column_stack([S.T @ p['stress'].ravel() for p in relaxed])
    C = (C + C.T) / 2
    force = []
    for strain, pre in zip(BASIS, relaxed):
        rr = []
        for e in fr.elements:
            u = np.r_[strain @ e['a'], np.zeros(3), strain @ e['b'], np.zeros(3)] + np.r_[pre['w'][e['di']], pre['w'][e['dj']]]
            rr.append(e['K'] @ u)
        force.append(rr)
    R = np.einsum('ael,ab->bel', np.array(force), la.inv(C))
    delta = np.array([e['b'] - e['a'] for e in fr.elements])
    vir = np.einsum('bei,ej->beij', R[:, :, 6:9], delta)
    vir = (vir + vir.transpose(0, 1, 3, 2)) / 2
    whole = np.column_stack([S.T @ v.sum(0).ravel() / abs(la.det(fr.A)) for v in vir])
    assert la.norm(whole - np.eye(6)) < 1e-10
    return (R, C, dict(whole_cell_identity_error=float(la.norm(whole - np.eye(6))), C_condition=float(np.linalg.cond(C))))

def window_calibration(fr, Rforce, counts):
    delta = np.array([e['b'] - e['a'] for e in fr.elements])
    vir = np.einsum('bei,ej,e->bij', Rforce[:, :, 6:9], delta, counts)
    vir = (vir + vir.transpose(0, 2, 1)) / 2
    vol = counts.sum() / len(fr.elements) * abs(la.det(fr.A))
    return np.column_stack([S.T @ v.ravel() / vol for v in vir])

def tight_variable(f, count=2, tol=2e-12):
    BH = f.cross(f.He)
    MH = np.einsum('aei,eij,bej->ab', f.affine, f.He, f.affine) - f.p0 * f.volume * (f.S.T @ volume_hessian(3) @ f.S)
    N = len(f.free) + 6

    def action(A, B, M, x):
        return np.r_[A @ x[:-6] + B @ x[-6:], B.T @ x[:-6] + M @ x[-6:]]
    Kop = sla.LinearOperator((N, N), matvec=lambda x: action(f.Kf, f.BK, f.MK, x), dtype=float)
    Hop = sla.LinearOperator((N, N), matvec=lambda x: action(f.Hf, BH, MH, x), dtype=float)
    cf = la.cho_factor(f.Ctotal)

    def inverse(b):
        y = f.factor.solve(b[:-6])
        eps = la.cho_solve(cf, b[-6:] - f.BK.T @ y)
        return np.r_[y - f.Z @ eps, eps]
    inv = sla.LinearOperator((N, N), matvec=inverse, dtype=float)
    ev, v = sla.eigsh(Hop, k=count, M=Kop, Minv=inv, which='LA', tol=tol, ncv=28, maxiter=10000, v0=np.random.default_rng(77).normal(size=N))
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    v = v[:, order]
    loads = 1 / ev
    resid = []
    for j in range(count):
        kv = Kop @ v[:, j]
        hv = Hop @ v[:, j]
        resid.append(float(la.norm(kv - loads[j] * hv) / (la.norm(kv) + abs(loads[j]) * la.norm(hv))))
    assert max(resid) < 1e-07, resid
    u = np.zeros((f.ndof, count))
    u[f.free] = v[:-6]
    return (loads, u, v[-6:], resid)

def weighted_quantiles(x, w, quantiles=[0, 0.05, 0.5, 0.95, 1]):
    order = np.argsort(x)
    x = np.asarray(x)[order]
    w = np.asarray(w)[order]
    cs = np.cumsum(w)
    cs = cs / cs[-1]
    return np.interp(quantiles, cs, x).tolist()
