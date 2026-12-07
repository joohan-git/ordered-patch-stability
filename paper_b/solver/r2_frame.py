import environment as env
import os, sys, time, json, gc, threading, traceback, hashlib, itertools
from types import SimpleNamespace
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import gemmi, psutil
from nonlinear_frame import NonlinearFrame, volume_terms
from nonlinear_beam import batch_energy, element_maps, quadrature
from inc_common import build, element_windows, window_reference_pressure, ec_graph, hydrate_ec, ConsistentFrame
from computations.validation.beam_validation import ConsistentAtlas
from computations.common.condensed_factor import CondensedFactor
from computations.common.acoustic_atlas import volume_hessian
import computations.inclusions.soft_frame as SF

def log(event, **kw):
    return None
env.log = log

def guard(label, cap=9000000000):
    return (threading.Event(), [0])

class LeanFactor(CondensedFactor):

    def __init__(self, K, njoint, block):
        self.njoint = njoint
        self.block = block
        self.direct = None
        if block == 0 or njoint == K.shape[0]:
            self.direct = sla.splu(K.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
            self.factor = self.direct
            self.internal_nnz = 0
        else:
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
            S = (K[:njoint, :njoint] - self.B @ Di @ self.B.T.conj()).tocsc()
            S.eliminate_zeros()
            self.factor = sla.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
        self.L = SimpleNamespace(nnz=int(self.factor.nnz))
        self.U = SimpleNamespace(nnz=0)
SF.CondensedFactor = LeanFactor

def graph_data(name):
    if name in ['mab', 'ecp']:
        path = env.STAGE / ('r12_graph_mab.json' if name == 'mab' else 'r9_graph_ecp.json')
        g = json.loads(path.read_text())
        d = dict(name=name, frac=np.asarray(g['frac']), A=np.asarray(g['A']), cn=np.asarray(g['cn']), edges=[(i, j, np.asarray(sh, int)) for i, j, sh in g['edges']], sg=gemmi.find_spacegroup_by_name(g['space_group']), lengths=g['lengths'])
    else:
        g = ec_graph(name)
        d = hydrate_ec(g)
    return (g, d)

class Frame(NonlinearFrame):

    def __init__(self, name='cco', L=1, div=4, uniform=0.02, Rf=0.34):
        self.started = time.perf_counter()
        self.name = name
        g, d = graph_data(name)
        SF.graph_data = lambda n: d
        self.graph_hash = hashlib.sha256(json.dumps(g, sort_keys=True, default=env.plain).encode()).hexdigest()
        self.f, self.info = build(name, L, Rf, div=div, uniform=uniform)
        f = self.f
        self.maps = element_maps(f.delta)
        self.length = la.norm(f.delta, axis=1)
        self.EA = f.areas
        self.EI = self.EA ** 2 / (4 * np.pi)
        self.quad = quadrature(6)
        self.n = len(f.free) + 6
        self.K0 = sp.bmat([[f.Kf, f.BK], [f.BK.T, f.MK]], format='csr')
        self.cf = la.cho_factor(f.Ctotal)
        self.pre = sla.LinearOperator((self.n, self.n), matvec=self.solve0, dtype=float)
        self.dense = self.n < 2000
        if self.dense:
            self.K0dense = self.K0.toarray()
        self.calls = 0
        fr = ConsistentFrame(name, 0.02, div, d)
        at = ConsistentAtlas(fr)
        pd = at.pd(pressure=True)
        self.PD = pd['bound'] * at.p0
        self.softmode = np.array(pd['strain_mode'])
        pre = fr.prestress('stress')
        if np.sum(self.softmode * pre['strain']) > 0:
            self.softmode *= -1
        p0 = float(-np.trace(pre['stress']) / 3)
        self.ref = dict(ef_per_pressure=np.asarray(pre['full_element_forces']) / p0)
        self.efref = self.ref['ef_per_pressure'][f.element_type]
        self.mid_distance, self.windows = element_windows(f, [2.0, 3.0])
        relaxed = [fr.relaxed(e) for e in f.basis]
        C = np.column_stack([f.S.T @ rr['stress'].ravel() for rr in relaxed])
        C = (C + C.T) / 2
        forces = []
        for E, rr in zip(f.basis, relaxed):
            forces.append([ee['K'] @ (np.r_[E @ ee['a'], np.zeros(3), E @ ee['b'], np.zeros(3)] + np.r_[rr['w'][ee['di']], rr['w'][ee['dj']]]) for ee in fr.elements])
        self.force_response = np.einsum('ael,ab->bel', np.array(forces), la.inv(C))
        self.ref_delta = np.array([ee['b'] - ee['a'] for ee in fr.elements])
        self.window_ref = {r: window_reference_pressure(f, mask, self.efref)[0] if mask.any() else 1.0 for r, mask in self.windows.items()}
        log('r2_build', name=name, L=L, div=div, R=f.R, ndof=self.n, elements=len(f.delta), PD=self.PD, graph_hash=self.graph_hash, info=self.info)

    def linear(self, count=3):
        f = self.f
        BH = f.cross(f.He)
        MH = np.einsum('aei,eij,bej->ab', f.affine, f.He, f.affine) - f.p0 * f.volume * (f.S.T @ volume_hessian(3) @ f.S)

        def action(x):
            return np.r_[f.Hf @ x[:-6] + BH @ x[-6:], BH.T @ x[:-6] + MH @ x[-6:]]
        H = sla.LinearOperator((self.n, self.n), matvec=action, dtype=float)
        if self.dense:
            HH = np.column_stack([action(v) for v in np.eye(self.n)])
            vv, V = la.eigh(HH, self.K0dense, subset_by_index=[self.n - count, self.n - 1])
        else:
            vv, V = sla.eigsh(H, k=count, M=self.K0, Minv=self.pre, which='LA', tol=2e-11, maxiter=3000, ncv=28, v0=np.random.default_rng(77).normal(size=self.n))
        ix = np.argsort(vv)[::-1]
        loads = f.p0 / vv[ix]
        V = V[:, ix]
        res = [float(la.norm(self.K0 @ v - p / f.p0 * action(v)) / (la.norm(self.K0 @ v) + abs(p / f.p0) * la.norm(action(v)))) for p, v in zip(loads, V.T)]
        return (loads, V, res)

    def solve(self, p, x=None, tol=2e-08, maxiter=24):
        t = time.perf_counter()
        x = np.zeros(self.n) if x is None else x.copy()
        history = []
        cached = None
        for it in range(maxiter):
            energy, r, K, data = self.evaluate(x, p) if cached is None else cached
            cached = None
            error = self.residual(r, p)
            history.append(error)
            log('newton', L=self.f.L, p=p, iteration=it, residual=error, energy=energy)
            if error < tol:
                return (x, K, data, dict(iterations=it, residual=error, history=history))
            if self.dense:
                dx = la.solve(K.toarray(), -r, assume_a='sym')
                info = 0
            else:
                cnt = [0]
                dx, info = sla.cg(K, -r, M=self.pre, rtol=min(1e-07, max(1e-11, error * 0.005)), atol=0, maxiter=600, callback=lambda y: cnt.__setitem__(0, cnt[0] + 1))
                log('linear_solve', iterations=cnt[0], info=info, p=p)
                if info:
                    log('cg_failure', p=p, info=info)
                    dx, info = sla.minres(K, -r, M=self.pre, rtol=1e-10, maxiter=1200)
            if info or not np.all(np.isfinite(dx)):
                raise RuntimeError(f'Newton linear solve failed {info}')
            alpha = 1.0
            for ls in range(12):
                xx = x + alpha * dx
                if la.det(np.eye(3) + np.einsum('a,aij->ij', xx[-6:], self.f.basis)) > 0:
                    trial = self.evaluate(xx, p)
                    er = self.residual(trial[1], p)
                    if er < error * (1 - 0.0001 * alpha) or er < tol:
                        cached = trial
                        break
                alpha *= 0.5
            else:
                log('line_search_failure', p=p, residual=error, history=history)
                raise RuntimeError('Newton line search failed')
            x = xx
        log('newton_failure', p=p, history=history)
        raise RuntimeError('Newton iteration limit')

    def eigen(self, K, count=3, v0=None, tol=2e-07):
        if self.dense or self.n > 100000:
            return super().eigen(K, count, v0, tol)
        t = time.perf_counter()
        A = K[:-6, :-6].tocsc()
        B = K[:-6, -6:].toarray()
        fac = LeanFactor(A, 6 * self.f.n0 * self.f.ncells - 3, 6 * (self.f.div - 1))
        if not np.array_equal(fac.factor.perm_r, fac.factor.perm_c):
            log('inertia_fallback', reason='different LU row/column permutations')
            return super().eigen(K, count, v0, tol)
        np.linalg.cholesky(fac.Dinv)
        node_neg = int(np.count_nonzero(fac.factor.U.diagonal() < 0))
        Z = fac.solve(B)
        C = K[-6:, -6:].toarray() - B.T @ Z
        C = (C + C.T) * 0.5
        cell_eig = la.eigvalsh(C)
        neg = node_neg + int(np.count_nonzero(cell_eig < 0))
        cf = la.lu_factor(C)

        def inverse(r):
            y = fac.solve(r[:-6])
            e = la.lu_solve(cf, r[-6:] - B.T @ y)
            return np.r_[y - Z @ e, e]
        inv = sla.LinearOperator(K.shape, matvec=inverse, dtype=float)
        k = max(count, neg + 2)
        if k > 12:
            return super().eigen(K, count, v0, tol)
        vals, V = sla.eigsh(K, k=k, M=self.K0, sigma=0.0, OPinv=inv, which='LM', tol=min(tol, 2e-10), v0=np.random.default_rng(20261202).normal(size=self.n), maxiter=1000)
        ix = np.argsort(vals)
        vals = vals[ix]
        V = V[:, ix]
        if np.count_nonzero(vals < 0) != neg:
            log('inertia_fallback', reason='closest eigenpairs did not capture every negative direction', negative_inertia=neg, values=vals)
            return super().eigen(K, count, v0, tol)
        vals = vals[:count]
        V = V[:, :count]
        res = [float(la.norm(K @ v - a * (self.K0 @ v)) / la.norm(self.K0 @ v)) for a, v in zip(vals, V.T)]
        if max(res) > 1e-07:
            raise RuntimeError(f'Current-tangent eigensolve residual {res}')
        log('eigen_current', L=self.f.L, values=vals, residuals=res, negative_inertia=neg)
        return (vals, V, res)

def amplitude(model, a, x, lam, c=None, tol=2e-08):
    if c is None:
        c = np.zeros(model.n)
        c[-6:] = -model.f.S.T @ model.softmode.ravel()
    x = x.copy()
    for it in range(35):
        _, r, K, data = model.evaluate(x, lam * model.PD)
        con = c @ x - a
        err = model.residual(r, lam * model.PD)
        if err < tol and abs(con) < 1e-11:
            assert la.eigvalsh(data['F'])[0] > 0
            return (x, lam, K, data, dict(iterations=it, residual=err, constraint=float(con)))
        _, vg, _, _ = volume_terms(x[-6:], model.f.basis, model.f.volume)
        rp = np.r_[np.zeros(model.n - 6), vg * model.PD]
        if model.dense:
            aug = np.zeros((model.n + 1, model.n + 1))
            aug[:-1, :-1] = K.toarray()
            aug[:-1, -1] = rp
            aug[-1, :-1] = c
            dz = la.solve(aug, -np.r_[r, con])
            dx = dz[:-1]
            dl = dz[-1]
        else:
            assert not np.any(c[:-6])
            A = K[:-6, :-6].tocsr()
            B = K[:-6, -6:].toarray()
            C = K[-6:, -6:].toarray()
            if model.n < 100000:
                fac = LeanFactor(A, 6 * model.f.n0 * model.f.ncells - 3, 6 * (model.f.div - 1))
                sol = fac.solve(np.column_stack([r[:-6], B]))
                y = sol[:, 0]
                Z = sol[:, 1:]
            else:
                pre = sla.LinearOperator(A.shape, matvec=model.f.factor.solve, dtype=float)
                solves = []
                for rhs in np.column_stack([r[:-6], B]).T:
                    z, info = sla.cg(A, rhs, M=pre, rtol=2e-11, atol=0, maxiter=1500)
                    if info:
                        raise RuntimeError(f'cell-amplitude nodal CG failed {info}')
                    solves.append(z)
                y = solves[0]
                Z = np.array(solves[1:]).T
            aug = np.zeros((7, 7))
            aug[:6, :6] = C - B.T @ Z
            aug[:6, 6] = rp[-6:]
            aug[6, :6] = c[-6:]
            dz = la.solve(aug, -np.r_[r[-6:] - B.T @ y, con])
            dx = np.r_[-y - Z @ dz[:6], dz[:6]]
            dl = dz[6]
        x += dx
        lam += dl
    raise RuntimeError(f'amplitude Newton failed a={a} residual={err}')
