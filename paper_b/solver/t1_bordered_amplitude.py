import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from r2_frame import LeanFactor, volume_terms, log

def amplitude(model, a, x, lam, c=None, tol=2e-08):
    if c is None:
        c = np.zeros(model.n)
        c[-6:] = -model.f.S.T @ model.softmode.ravel()
    assert not np.any(c[:-6]), 'This exact parent condensation assumes a cell-only constraint.'
    x = x.copy()
    cached = None
    history = []
    linear_residuals = []
    volume_control = getattr(model, 'volume_control', False)
    con_tol = 1e-13 if volume_control else 1e-11
    nn = model.n - 6
    nj = 6 * model.f.n0 * model.f.ncells - 3
    perm = np.r_[np.arange(nj), np.arange(nn, model.n + 1), np.arange(nj, nn)]
    scale = max(abs(a), 1e-06)
    for it in range(24):
        _, r, K, data = model.evaluate(x, lam * model.PD) if cached is None else cached
        cached = None
        con = float((1 - data['volume'] / model.f.volume if volume_control else c @ x) - a)
        err = model.residual(r, lam * model.PD)
        merit = max(err, abs(con) / scale)
        history.append(dict(iteration=it, residual=err, constraint=con, ratio_PD=lam))
        log('amplitude_bordered_newton', target=a, **history[-1])
        if err < tol and abs(con) < con_tol:
            assert la.eigvalsh(data['F'])[0] > 0
            return (x, lam, K, data, dict(iterations=it, residual=err, constraint=con, history=history, linear_residuals=linear_residuals, control='volume reduction' if volume_control else 'cell amplitude', solver='full bordered parent-condensed Newton with residual line search'))
        _, vg, _, _ = volume_terms(x[-6:], model.f.basis, model.f.volume)
        rp = np.r_[np.zeros(nn), vg * model.PD]
        cg = np.r_[np.zeros(nn), -vg / model.f.volume] if volume_control else c
        aug = sp.bmat([[K, sp.csr_matrix(rp[:, None])], [sp.csr_matrix(cg[None, :]), sp.csr_matrix((1, 1))]], format='csr')
        rhs = -np.r_[r, con]
        fac = LeanFactor(aug[perm, :][:, perm], nj + 7, 6 * (model.f.div - 1))
        dz = np.empty(model.n + 1)
        dz[perm] = fac.solve(rhs[perm])
        er = float(la.norm(aug @ dz - rhs) / max(la.norm(rhs), 1e-30))
        linear_residuals.append(er)
        if er > 1e-07 or not np.all(np.isfinite(dz)):
            raise RuntimeError(f'Bordered Newton linear residual {er}')
        del fac, aug
        alpha = 1.0
        for ls in range(12):
            xx = x + alpha * dz[:-1]
            ll = lam + alpha * dz[-1]
            F = np.eye(3) + np.einsum('a,aij->ij', xx[-6:], model.f.basis)
            if ll > 0 and la.eigvalsh(F)[0] > 0:
                trial = model.evaluate(xx, ll * model.PD)
                te = model.residual(trial[1], ll * model.PD)
                tc = float((1 - trial[3]['volume'] / model.f.volume if volume_control else c @ xx) - a)
                tm = max(te, abs(tc) / scale)
                if tm < merit * (1 - 0.0001 * alpha) or (te < tol and abs(tc) < con_tol):
                    cached = trial
                    break
            alpha *= 0.5
        else:
            raise RuntimeError(f'Bordered amplitude line search failed a={a} residual={err} constraint={con}')
        log('amplitude_bordered_step', target=a, alpha=alpha, linear_residual=er)
        x = xx
        lam = ll
    raise RuntimeError(f'Bordered amplitude iteration limit a={a} residual={err}')
