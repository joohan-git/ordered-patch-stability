from r4_common import *
from r3_tensor import one as tensor_thresholds
from r5_pardiso import PardisoCondensed
import r4_common as _r4
_r4.LeanFactor = PardisoCondensed
LeanFactor = PardisoCondensed
EXT = read(HERE / 'r5_extension_protocol.json')
COND = read(HERE / 'r5_conditional_protocol.json')
BaseIterativeTangent = IterativeTangent

class IterativeTangent(BaseIterativeTangent):

    def tangent(self, t):
        if t in self.cache:
            return self.cache[t]
        if not hasattr(self.f, '_deflation'):
            return super().tangent(t)
        f = self.f
        A = (f.Kf - t * f.Hf).tocsr()
        B = self.BK - t * self.BH
        V, roots = f._deflation
        assert t < min(roots)
        coeff = t / (roots - t)

        def precondition(x):
            return f.factor.solve(x) + V @ (coeff[:, None] * (V.T @ x))
        X = f.factor.solve(B)
        R = B - A @ X
        bn = np.maximum(la.norm(B, axis=0), 1e-30)
        active = la.norm(R, axis=0) > 2e-11 * bn
        counts = np.zeros(9, int)
        if np.any(active):
            Z = precondition(R)
            P = Z.copy()
            rz = np.einsum('ij,ij->j', R, Z)
            for step in range(6000):
                P[:, ~active] = 0
                Q = A @ P
                den = np.einsum('ij,ij->j', P, Q)
                assert np.all(den[active] > 0), (t, step, den)
                alpha = np.divide(rz, den, out=np.zeros(9), where=active)
                X += P * alpha
                R -= Q * alpha
                counts[active] += 1
                newactive = la.norm(R, axis=0) > 2e-11 * bn
                if not np.any(newactive):
                    break
                active = newactive
                Z = precondition(R)
                newrz = np.einsum('ij,ij->j', R, Z)
                beta = np.divide(newrz, rz, out=np.zeros(9), where=active)
                P = Z + P * beta
                rz = newrz
            else:
                raise RuntimeError(('batched PCG iteration limit', t))
        residual = la.norm(A @ X - B, axis=0) / bn
        assert max(residual) < 1e-08, (t, residual)
        counts = counts.tolist()
        C = (self.MK - t * self.MH - B.T @ X) / f.volume
        C = (C + C.T) / 2
        self.cache[t] = C
        self.iterations[t] = counts
        return C

def eigenpair(f, k=None, count=2, tol=2e-11):
    gamma = k is None or la.norm(k) < 1e-12
    K = f.Kf if gamma else f.assemble(f.Ke, k).tocsc()
    H = f.Hf if gamma else f.assemble(f.He, k).tocsc()
    if not gamma and np.max(np.abs(2 * np.array(k) - np.rint(2 * np.array(k)))) < 1e-12:
        assert np.max(abs(K.data.imag)) < 1e-12 * np.max(abs(K.data.real))
        assert np.max(abs(H.data.imag)) < 1e-12 * np.max(abs(H.data.real))
        K = K.real.tocsc()
        H = H.real.tocsc()
    fac = f.factor if gamma else LeanFactor(K, 6 * f.n0 * f.ncells, 6 * (f.div - 1))
    inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=K.dtype)
    v0 = np.random.default_rng(77).normal(size=K.shape[0])
    if not gamma and hasattr(f, '_deflation'):
        z = np.zeros(f.ndof)
        m = f._deflation[0]
        z[f.free] = m[:, 0] + 0.25 * m[:, 1]
        v0 = z / la.norm(z) + 0.001 * v0 / la.norm(v0)
    vals, V = sla.eigsh(H, k=count, M=K, Minv=inv, which='LA', tol=tol, ncv=28, maxiter=10000, v0=v0)
    ix = np.argsort(vals)[::-1]
    loads = 1 / vals[ix]
    V = V[:, ix]
    residual = []
    for j, t in enumerate(loads):
        kv = K @ V[:, j]
        hv = H @ V[:, j]
        residual.append(float(la.norm(kv - t * hv) / (la.norm(kv) + abs(t) * la.norm(hv))))
    assert max(residual) < 1e-07, residual
    if gamma:
        u = np.zeros((f.ndof, count))
        u[f.free] = V
    else:
        u = V
    return (loads, u, residual)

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
    v0 = np.random.default_rng(77).normal(size=N)
    if hasattr(f, '_deflation'):
        m = f._deflation[0]
        z = np.r_[m[:, 0] + 0.25 * m[:, 1], np.zeros(6)]
        v0 = z / la.norm(z) + 0.001 * v0 / la.norm(v0)
    ev, v = sla.eigsh(Hop, k=count, M=Kop, Minv=inv, which='LA', tol=tol, ncv=28, maxiter=10000, v0=v0)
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

def calibrate(f, sample, tag):
    start = time.perf_counter()
    fr = crystal(2)
    Rforce, C, check = response_basis(fr)
    mid = f.posfrac[f.dofs[:, 0] // 6] + f.delta @ la.inv(f.A) / 2
    dm = f.distance(mid)
    ef = f.pre['full_element_forces'] / f.p0
    windows = []
    for r in COND['transfer']['window_radii']:
        mask = dm < r
        assert np.all(f.parent_soft[f.parents][mask])
        counts = np.bincount(f.element_type[mask], minlength=len(fr.elements))
        M = window_calibration(fr, Rforce, counts)
        vir = np.einsum('ei,ej->ij', ef[mask, 6:9], f.delta[mask])
        vir = (vir + vir.T) / 2
        vol = counts.sum() / len(fr.elements) * abs(la.det(fr.A))
        raw = vir / vol
        sig = (S @ la.solve(M, S.T @ raw.ravel())).reshape(3, 3)
        s = -np.trace(sig) / 3
        X = Rforce[:, f.element_type[mask], :].reshape(6, -1).T
        coeff = la.lstsq(X, ef[mask].ravel())[0]
        fit = (S @ coeff).reshape(3, 3)
        windows.append(dict(radius=r, elements=int(mask.sum()), M=M, M_condition=float(np.linalg.cond(M)), sigma_per_applied=sig, s=s, normalized_path=sig / s, deviatoric_ratio=la.norm(sig + s * np.eye(3)) / (np.sqrt(3) * s), wrench_fit_sigma=fit, wrench_fit_relative_residual=la.norm(X @ coeff - ef[mask].ravel()) / la.norm(ef[mask])))
    out = dict(tag=tag, R=sample['R'], L=f.L, seed=sample['seed'], origin=f.origin, calibration_self_check=check, windows=windows, preload_residual=f.pre['residual'], frozen_before_any_instability_solve=True)
    path = HERE / f'r5_preload_{tag}.json'
    dump(path, out)
    preload_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    primary = next((w for w in windows if w['radius'] == 2.0))
    primary_path = tensor_thresholds(2, primary['normalized_path'], primary['s'], True)
    out['primary_path'] = primary_path
    out['sensitivity_paths'] = []
    for w in windows:
        if w['radius'] == 2.0:
            continue
        row = tensor_thresholds(2, w['normalized_path'], w['s'], False)
        row['window_radius'] = w['radius']
        out['sensitivity_paths'].append(row)
    sig = np.array(primary['wrench_fit_sigma'])
    sf = -np.trace(sig) / 3
    out['wrench_fit_path'] = tensor_thresholds(2, sig / sf, sf, False)
    dump(HERE / f'r5_calibration_{tag}.json', out)
    return out

def conditional_references(cal):
    p = cal['primary_path']
    ref = dict(code='all_soft_measured_tensor', p_PD=p['p_PD_applied'], p_first=p['p_PD_applied'], p_loc=p['p_loc_applied'])
    return {name: ref for name in ['all_soft', 'weakest_first', 'weakest_localizable']}

def conditional_diagnostics(f, sample, best, cal):
    pc, kind, vec, ep, k = best
    p = cal['primary_path']
    R = sample['R']
    rho1 = pc / p['p_PD_applied']
    rholoc = pc / p['p_loc_applied']
    out = dict(R=R, rho_1=rho1, rho_loc=rholoc, eta=(p['s'] * pc - p['p_PD']) / (p['p_loc'] - p['p_PD']), s=p['s'], T=p['T'], p_PD=p['p_PD'], p_loc=p['p_loc'], pass_PD_margin=rho1 / 1.01 > 1.2, pass_loc_band=abs(rholoc - 1) <= 0.05, forced_block_count=sample['forced_block_count'], exterior_soft_count=sample['exterior_soft_count'], window_s_range=[min((w['s'] for w in cal['windows'])), max((w['s'] for w in cal['windows']))], window_rho1=[pc / q['p_PD_applied'] for q in cal['sensitivity_paths']], window_rholoc=[pc / q['p_loc_applied'] for q in cal['sensitivity_paths']], wrench_fit_rholoc=pc / cal['wrench_fit_path']['p_loc_applied'], PD_work_convention_relative_change=p['p_PD_Green_deviatoric'] / p['p_PD'] - 1)
    if vec is None:
        out.update(pass_core=False, mode_class='extended acoustic', regions={})
        return out
    ue = vec[f.dofs].astype(complex)
    if ep is not None:
        ue += np.einsum('a,aei->ei', ep, f.affine)
    if k is not None:
        ue[:, 6:] *= np.exp(2j * np.pi * (f.shifts @ k))[:, None]
    ke = np.einsum('ei,eij,ej->e', ue.conj(), f.Ke, ue).real
    hi = np.einsum('ei,eij,ej->e', ue.conj(), f.He, ue).real / f.p0
    d = f.element_distance
    core = d < max(0.5 * R, R - max(f.data['lengths']))
    sphere = d <= R
    forced = np.array(sample['forced_blocks'], bool)[tuple(f.parent_block.T)][f.parents]
    masks = dict(core=core, shell=sphere & ~core, sphere=sphere, forced_halo=forced & ~sphere, random_exterior=~forced)
    fr = crystal(2)
    Rf, _, _ = response_basis(fr)
    pred = np.einsum('b,bel->el', S.T @ np.array(p['T']).ravel(), Rf)
    hp = -batch_geo(f.delta, pred[f.element_type])
    hr = np.einsum('ei,eij,ej->e', ue.conj(), hp, ue).real
    out['regions'] = {}
    for name, m in masks.items():
        sh = hi[m].sum() / hr[m].sum() if abs(hr[m].sum()) > 1e-20 else None
        out['regions'][name] = dict(K_fraction=float(ke[m].sum() / ke.sum()), H_fraction=float(hi[m].sum() / hi.sum()), s_H=sh, rho_1_H=None if sh is None else sh * pc / p['p_PD'], rho_loc_H=None if sh is None else sh * pc / p['p_loc'])
    out['pass_core'] = bool(out['regions']['core']['K_fraction'] >= 0.9)
    disjoint = ['core', 'shell', 'forced_halo', 'random_exterior']
    out['mode_class'] = max(disjoint, key=lambda name: out['regions'][name]['K_fraction'])
    out['radial_K_mean_over_R'] = float(np.dot(d, ke) / ke.sum() / R)
    out['mode_H_rholoc_diagnostic'] = float(hi.sum() / hr.sum() * pc / p['p_loc'])
    return out
