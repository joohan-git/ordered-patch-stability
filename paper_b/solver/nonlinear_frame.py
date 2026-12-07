import environment as env
import time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from nonlinear_beam import batch_energy, element_maps, quadrature
from inc_common import build, crystal_reference_forces, element_windows, window_reference_pressure, ec_graph, hydrate_ec, ConsistentFrame

def volume_terms(e, basis, V):
    F = np.eye(3) + np.einsum('a,aij->ij', e, basis)
    J = la.det(F)
    Fi = la.inv(F)
    tr = np.einsum('ij,aji->a', Fi, basis)
    h = J * (np.outer(tr, tr) - np.einsum('ij,ajk,kl,bli->ab', Fi, basis, Fi, basis))
    return (V * J, V * J * tr, V * h, F)

class NonlinearFrame:

    def __init__(self, L=1, Rf=0.34, uniform=0.02, div=2, ngauss=6):
        self.started = time.perf_counter()
        self.f, self.info = build('cco', L, Rf, div=div, uniform=uniform)
        f = self.f
        self.maps = element_maps(f.delta)
        self.length = la.norm(f.delta, axis=1)
        self.EA = f.areas
        self.EI = self.EA ** 2 / (4 * np.pi)
        self.quad = quadrature(ngauss)
        self.n = len(f.free) + 6
        self.K0 = sp.bmat([[f.Kf, f.BK], [f.BK.T, f.MK]], format='csr')
        self.cf = la.cho_factor(f.Ctotal)
        self.pre = sla.LinearOperator((self.n, self.n), matvec=self.solve0, dtype=float)
        self.dense = self.n < 2000
        if self.dense:
            self.K0dense = self.K0.toarray()
        self.calls = 0
        self.softmode = np.array([[0.8112340669303562, 0, 0], [0, -0.48662688898231743, 0], [0, 0, -0.32418136832801736]])
        self.mid_distance, self.windows = element_windows(f, [2.0, 3.0])
        self.ref = crystal_reference_forces('cco', div=div)
        self.efref = self.ref['ef_per_pressure'][f.element_type]
        fr = ConsistentFrame('cco', 0.02, div, hydrate_ec(ec_graph('cco')))
        relaxed = [fr.relaxed(e) for e in f.basis]
        C = np.column_stack([f.S.T @ rr['stress'].ravel() for rr in relaxed])
        C = (C + C.T) / 2
        forces = []
        for E, rr in zip(f.basis, relaxed):
            forces.append([ee['K'] @ (np.r_[E @ ee['a'], np.zeros(3), E @ ee['b'], np.zeros(3)] + np.r_[rr['w'][ee['di']], rr['w'][ee['dj']]]) for ee in fr.elements])
        self.force_response = np.einsum('ael,ab->bel', np.array(forces), la.inv(C))
        self.ref_delta = np.array([ee['b'] - ee['a'] for ee in fr.elements])
        self.window_ref = {r: window_reference_pressure(f, mask, self.efref)[0] if mask.any() else 1.0 for r, mask in self.windows.items()}
        env.log('build', L=L, R=f.R, ndof=self.n, elements=len(f.delta), info=self.info)

    def solve0(self, r):
        f = self.f
        w = f.factor.solve(r[:-6])
        e = la.cho_solve(self.cf, r[-6:] - f.BK.T @ w)
        return np.r_[w - f.Z @ e, e]

    def element_displacements(self, x):
        f = self.f
        w = np.zeros(f.ndof)
        w[f.free] = x[:-6]
        u = w[f.dofs] + np.einsum('a,aei->ei', x[-6:], f.affine)
        return u

    def evaluate(self, x, p):
        f = self.f
        u = self.element_displacements(x)
        q = np.einsum('eij,ej->ei', self.maps, u)
        en, ef, ke = batch_energy(q, self.length, self.EA, self.EI, self.maps, *self.quad)
        node = f.scatter(ef)[f.free]
        cell = np.einsum('aei,ei->a', f.affine, ef)
        vol, vg, vh, F = volume_terms(x[-6:], f.basis, f.volume)
        r = np.r_[node, cell + p * vg]
        A = f.assemble(ke)[f.free, :][:, f.free]
        B = f.cross(ke)
        C = np.einsum('aei,eij,bej->ab', f.affine, ke, f.affine, optimize=True) + p * vh
        K = sp.bmat([[A, B], [B.T, C]], format='csr')
        self.calls += 1
        return (float(en.sum() + p * (vol - f.volume)), r, K, dict(en=en, ef=ef, ke=ke, F=F, volume=vol, u=u))

    def residual(self, r, p):
        load = np.r_[np.zeros(self.n - 6), np.array([1.0, 1.0, 1.0, 0, 0, 0]) * max(abs(p), 1e-12) * self.f.volume]
        denom = np.sqrt(load @ self.solve0(load))
        return float(np.sqrt(max(0.0, r @ self.solve0(r))) / denom)

    def solve(self, p, x=None, tol=2e-08, maxiter=24):
        t = time.perf_counter()
        if x is None:
            x = np.zeros(self.n)
        else:
            x = x.copy()
        history = []
        for it in range(maxiter):
            energy, r, K, data = self.evaluate(x, p)
            error = self.residual(r, p)
            history.append(error)
            env.log('newton', L=self.f.L, p=p, iteration=it, residual=error, energy=energy)
            if error < tol:
                return (x, K, data, dict(iterations=it, residual=error, history=history))
            if self.dense:
                dx = la.solve(K.toarray(), -r, assume_a='sym')
                info = 0
                cnt = [0]
            else:
                cnt = [0]
                dx, info = sla.cg(K, -r, M=self.pre, rtol=min(1e-07, max(1e-11, error * 0.005)), atol=0, maxiter=600, callback=lambda y: cnt.__setitem__(0, cnt[0] + 1))
                env.log('linear_solve', iterations=cnt[0], info=info, p=p)
                if info:
                    env.log('cg_failure', p=p, info=info)
                    dx, info = sla.minres(K, -r, M=self.pre, rtol=1e-10, maxiter=1200)
            if info or not np.all(np.isfinite(dx)):
                raise RuntimeError(f'Newton linear solve failed {info}')
            alpha = 1.0
            for ls in range(12):
                xx = x + alpha * dx
                if la.det(np.eye(3) + np.einsum('a,aij->ij', xx[-6:], self.f.basis)) > 0:
                    ee, rr, _, _ = self.evaluate(xx, p)
                    er = self.residual(rr, p)
                    if er < error * (1 - 0.0001 * alpha) or er < tol:
                        break
                alpha *= 0.5
            else:
                env.log('line_search_failure', p=p, residual=error, history=history)
                raise RuntimeError('Newton line search failed')
            x = xx
        env.log('newton_failure', p=p, history=history)
        raise RuntimeError('Newton iteration limit')

    def eigen(self, K, count=3, v0=None, tol=2e-07):
        t = time.perf_counter()
        if self.dense:
            vals, vec = la.eigh(K.toarray(), self.K0dense, subset_by_index=[0, count - 1])
        else:
            vals, vec = sla.eigsh(self.K0 - K, k=count, M=self.K0, Minv=self.pre, which='LA', tol=tol, maxiter=1500, v0=v0 if v0 is not None else np.random.default_rng(20261202).normal(size=self.n))
            vals = 1 - vals
            order = np.argsort(vals)
            vals = vals[order]
            vec = vec[:, order]
        res = [float(la.norm(K @ v - a * (self.K0 @ v)) / max(la.norm(self.K0 @ v), 1e-30)) for a, v in zip(vals, vec.T)]
        env.log('eigen', L=self.f.L, values=vals, residuals=res)
        return (vals, vec, res)

    def diagnostics(self, x, p, data):
        f = self.f
        ef = data['ef']
        du = data['u'][:, 6:9] - data['u'][:, :3]
        current = f.delta + du
        out = dict(p=p, cell_strain=np.einsum('a,aij->ij', x[-6:], f.basis), J=data['volume'] / f.volume, max_rotation=float(la.norm(data['u'][:, 3:6], axis=1).max()), windows={})
        for name, mask in [('patch', f.element_distance <= f.R), ('r2', self.windows[2.0]), ('r3', self.windows[3.0])]:
            if not mask.any():
                continue
            grad = la.lstsq(f.delta[mask], du[mask])[0].T
            F = np.eye(3) + grad
            vol = mask.sum() / (f.m0 * f.div) * f.cell_volume
            nominal = np.einsum('ei,ej->ij', ef[mask, 6:9], f.delta[mask]) / vol
            cauchy = np.einsum('ei,ej->ij', ef[mask, 6:9], current[mask]) / (vol * la.det(F))
            nomp = -np.trace(nominal) / 3
            cp = -np.trace(cauchy) / 3
            refp = window_reference_pressure(f, mask, self.efref)[0]
            out['windows'][name] = dict(gradient=grad, soft_amplitude=float(np.sum((grad + grad.T) * 0.5 * self.softmode)), green_soft_amplitude=float(np.sum((F.T @ F - np.eye(3)) * 0.5 * self.softmode)), nominal_pressure=nomp, cauchy_pressure=cp, s_nominal=nomp / p if p else None, s_cauchy=cp / p if p else None, reference_window_pressure=refp, s_nominal_calibrated=nomp / (p * refp) if p else None, s_cauchy_calibrated=cp / (p * refp) if p else None)
            counts = np.bincount(f.element_type[mask], minlength=len(self.ref_delta))
            vir = np.einsum('bei,ej,e->bij', self.force_response[:, :, 6:9], self.ref_delta, counts) / vol
            calib = np.column_stack([f.S.T @ ((vv + vv.T) * 0.5).ravel() for vv in vir])
            sigma = (f.S @ la.solve(calib, f.S.T @ ((nominal + nominal.T) * 0.5).ravel())).reshape(3, 3)
            sigc = (f.S @ la.solve(calib, f.S.T @ ((cauchy + cauchy.T) * 0.5).ravel())).reshape(3, 3)
            out['windows'][name].update(nominal_tensor=nominal, cauchy_tensor=cauchy, calibrated_nominal_tensor=sigma, calibrated_cauchy_tensor=sigc, s_tensor_nominal=-np.trace(sigma) / (3 * p) if p else None, s_tensor_cauchy=-np.trace(sigc) / (3 * p) if p else None)
        w = np.zeros(f.ndof)
        w[f.free] = x[:-6]
        wn = w.reshape(-1, 6)[:f.n0 * f.ncells, :3]
        frac = f.posfrac[:f.n0 * f.ncells]
        X = ((frac - f.center + f.L / 2) % f.L - f.L / 2) @ f.A
        E = np.einsum('a,aij->ij', x[-6:], f.basis)
        nodal_u = wn + X @ E.T
        out['node_fits'] = {}
        for label, radius in [('r2', 2.0), ('r3', 3.0), ('patch', f.R)]:
            mask = la.norm(X, axis=1) < radius
            if mask.sum() < 5:
                continue
            coeff = la.lstsq(np.c_[X[mask], np.ones(mask.sum())], nodal_u[mask])[0]
            grad = coeff[:3].T
            out['node_fits'][label] = dict(nodes=int(mask.sum()), gradient=grad, soft_amplitude=float(np.sum((grad + grad.T) * 0.5 * self.softmode)), fit_rms=float(la.norm(np.c_[X[mask], np.ones(mask.sum())] @ coeff - nodal_u[mask]) / np.sqrt(mask.sum())))
        return out

    def mode_stats(self, v):
        f = self.f
        w = np.zeros(f.ndof)
        w[f.free] = v[:-6]
        stats = f.stats(w, v[-6:])
        stats.pop('tile_energy', None)
        ue = self.element_displacements(v)
        en = np.einsum('ei,eij,ej->e', ue, f.Ke, ue)
        stats['energy_weighted_radius'] = float(np.sum(en * self.mid_distance) / en.sum())
        stats['peak_element_radius'] = float(self.mid_distance[np.argmax(en)])
        stats['cell_mode'] = v[-6:]
        return stats
