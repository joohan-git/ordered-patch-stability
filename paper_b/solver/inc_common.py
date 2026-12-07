from s1_common import *
import gc
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import computations.inclusions.soft_frame as SF
from computations.common.sparse_frames import InclusionFrame, batch_geo
from computations.validation.beam_validation import ConsistentFrame
from computations.common.acoustic_atlas import volume_hessian
SF.graph_data = lambda name: hydrate_ec(ec_graph(name))

def estimate_memory_GB(name, L, div=2, complex_=False):
    m = read(EC_MANIFEST)
    g = next((x for x in m['graphs'] if x['name'] == name))
    n0, m0 = (len(g['fractional_nodes']), len(g['edges']))
    N = 6 * (n0 + (div - 1) * m0) * L ** 3
    base = 2.32 * (N / 144000) ** (4 / 3)
    return dict(dofs=N)

def build(name, L, R_fraction, rin=0.02, rout=0.03, div=2, uniform=None):
    T = Timer()
    f = InclusionFrame(name, L, R_fraction, rin, rout, div, uniform)
    f.preload('pressure')
    info = dict(factor_nnz=int(f.factor_nnz), ndof=f.ndof, elements=len(f.Ke))
    return (f, info)

def crystal_reference_forces(name, radius=0.02, div=2):
    g = ec_graph(name)
    fr = ConsistentFrame(name, radius, div, hydrate_ec(g))
    pre = fr.prestress('stress')
    p0 = float(-np.trace(pre['stress']) / 3)
    ef = np.asarray(pre['full_element_forces']) / p0
    delta = np.array([e['b'] - e['a'] for e in fr.elements])
    return dict(ef_per_pressure=ef, delta=delta, p0=p0, stress=pre['stress'] / p0)

def element_windows(f, radii):
    mid_frac = f.posfrac[f.dofs[:, 0] // 6] + f.delta @ la.inv(f.A) / 2
    d = f.distance(mid_frac)
    return (d, {r: d < r for r in radii})

def window_stress(f, mask):
    ef = f.pre['full_element_forces']
    vir = np.einsum('ei,ej->eij', ef[mask, 6:9], f.delta[mask])
    vir = (vir + vir.transpose(0, 2, 1)) / 2
    per_cell = f.m0 * f.div
    vol = mask.sum() / per_cell * f.cell_volume
    return vir.sum(0) / vol

def schur(f, t, tol=1e-11):
    BH = f.cross(f.He)
    MH = np.einsum('aei,eij,bej->ab', f.affine, f.He, f.affine) - f.p0 * f.volume * (f.S.T @ volume_hessian(3) @ f.S)
    A = (f.Kf - t * f.Hf).tocsr()
    B = f.BK - t * BH
    M = f.MK - t * MH
    pre = sla.LinearOperator(A.shape, matvec=f.factor.solve, dtype=float)
    X = np.zeros_like(B)
    its = []
    for a in range(B.shape[1]):
        x0 = f.Z[:, a] if t == 0 else None
        cnt = [0]
        x, info = sla.cg(A, B[:, a], x0=x0, rtol=tol, atol=0.0, M=pre, maxiter=2000, callback=lambda xk: cnt.__setitem__(0, cnt[0] + 1))
        if info != 0:
            raise RuntimeError(f'CG failed at t={t}: info={info}')
        X[:, a] = x
        its.append(cnt[0])
    S = M - B.T @ X
    return ((S + S.T) / 2, its)

def window_reference_pressure(f, mask, efc):
    vir = np.einsum('ei,ej->eij', efc[mask, 6:9], f.delta[mask])
    vir = (vir + vir.transpose(0, 2, 1)) / 2
    vol = mask.sum() / (f.m0 * f.div) * f.cell_volume
    sig = vir.sum(0) / vol
    return (float(-np.trace(sig) / 3), sig)
