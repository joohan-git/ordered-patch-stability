from r7_common import *
from r3_common import volume_hessian

def phase(fc, force, sigma):
    ef = np.einsum('b,bel->el', S.T @ np.asarray(sigma).ravel(), force)
    fc.Gm = list(batch_geo(np.array([e['b'] - e['a'] for e in fc.elements]), ef))
    fc.affine_matrices()
    v = abs(la.det(fc.A))
    return (fc.affineK / v, fc.affineH / v)

def schur(M, n):
    return M[-n:, -n:] - M[-n:, :-n] @ la.solve(M[:-n, :-n], M[:-n, -n:], assume_a='sym')

def root(K, H):
    d = 1 / np.sqrt(np.diag(K))
    Kw = K * d[:, None] * d
    Hw = H * d[:, None] * d
    val, U = la.eigh(Hw, Kw, subset_by_index=[len(K) - 1, len(K) - 1], check_finite=False)
    p = float(1 / val[0])
    u = d * U[:, 0]
    residual = float(la.norm(K @ u - p * H @ u) / (la.norm(K @ u) + p * la.norm(H @ u)))
    return (p, u, residual)

def predict(pred, fc=None, force=None, Cp=None, ritz=True, matrix_acoustic=True):
    t0 = time.perf_counter()
    cpu = time.process_time()
    if fc is None:
        fc, at, g = crystal(pred['net'], pred['graph'])
        force, Cp, _ = response_basis(fc)
    fm, am, gm = crystal(pred['net'], pred['graph'], 0.03)
    fm_force, Cm, _ = response_basis(fm)
    f = pred['fraction']
    sigmai = np.asarray(pred['sigma_pred'])
    sigmam = (-np.eye(3) - f * sigmai) / (1 - f)
    P = np.asarray(pred['periodic'][-1]['P'])
    Q = la.inv(P) - Cm / (1 - f)
    Q = (Q + Q.T) / 2
    Qi = la.eigvalsh(Q, Cm)
    assert min(Qi) > -1e-08, Qi
    Ki, Hi = phase(fc, force, sigmai)
    Km, Hm = phase(fm, fm_force, sigmam)
    rawKm, rawHm = (Km.copy(), Hm.copy())
    if ritz:

        def restrict_correctors(K, H):
            V = np.vstack([-la.solve(K[:-9, :-9], K[:-9, -9:], assume_a='pos'), np.eye(9)])
            return (V.T @ K @ V, V.T @ H @ V)
        Ki, Hi = restrict_correctors(Ki, Hi)
        Km, Hm = restrict_correctors(Km, Hm)
    ni = len(Ki) - 9
    nm = len(Km) - 9
    n = ni + nm + 6 + 9
    Bi = np.zeros((ni + 9, n))
    Bm = np.zeros((nm + 9, n))
    Bi[:ni, :ni] = np.eye(ni)
    Bm[:nm, ni:ni + nm] = np.eye(nm)
    Bi[-9:, -15:-9] = S
    Bm[-9:, -15:-9] = -f / (1 - f) * S
    Bi[-9:, -9:] = np.eye(9)
    Bm[-9:, -9:] = np.eye(9)
    K = f * Bi.T @ Ki @ Bi + (1 - f) * Bm.T @ Km @ Bm
    H = f * Bi.T @ Hi @ Bi + (1 - f) * Bm.T @ Hm @ Bm
    K[-15:-9, -15:-9] += f * Q
    Hpressure = H.copy()
    Hpressure[-9:, -9:] -= volume_hessian(3)
    B = np.zeros((n, n - 3))
    B[:-9, :-6] = np.eye(n - 9)
    B[-9:, -6:] = S
    K6 = B.T @ K @ B
    H6 = B.T @ Hpressure @ B
    pG, v, res = root(K6, H6)
    u = B @ v
    D = np.asarray(Cp) - Cm
    Cexpected = Cm + f * D @ la.solve(np.eye(6) + P @ D, np.eye(6))
    C0 = schur(K, 9)
    zeroerr = float(la.norm(S.T @ C0 @ S - Cexpected) / la.norm(Cexpected))
    assert zeroerr < 1e-08, (pred['net'], zeroerr)
    energy_i = float(f * (Bi @ u) @ Ki @ (Bi @ u))
    energy_m = float((1 - f) * (Bm @ u) @ Km @ (Bm @ u))
    energy_q = float(f * u[-15:-9] @ Q @ u[-15:-9])
    e_total = energy_i + energy_m + energy_q
    modes = [dict(kind='Gamma', k=[0.0, 0.0, 0.0], pressure=float(fm.eigen([0, 0, 0], 1)[0]))]
    for k in pred['bloch_vectors']:
        modes.append(dict(kind='Bloch', k=k, pressure=float(fm.eigen(k, 1)[0])))
    thick = min(modes, key=lambda x: x['pressure'])
    pM = thick['pressure']
    ma = None
    if matrix_acoustic:
        ub = modes[0]['pressure'] * (1 - 1e-05)
        M0 = schur(rawKm, 9)

        def acvalue(p):
            return acoustic_min(schur(rawKm - p * rawHm, 9), M0)
        aa = acvalue(ub)
        if aa['value'] > 0:
            ma = dict(censored=True, p_bound=ub, at_upper=aa)
        else:
            pa = brentq(lambda p: acvalue(p)['value'], 0, ub, xtol=ub * 1e-09, rtol=1e-09)
            ma = dict(censored=False, pressure=pa, at_root=acvalue(pa))
            pM = min(pM, pa)
    pib, _, _ = root(K[:-9, :-9], H[:-9, :-9])
    check = min(pG, pib) * (1 - 1e-05)
    Ct = schur(K - check * H, 9)
    ac = acoustic_min(Ct, C0)
    pA = None
    if ac['value'] < 0:
        pA = brentq(lambda p: acoustic_min(schur(K - p * H, 9), C0)['value'], 0, check, xtol=check * 1e-09, rtol=1e-09)
    Cpressure = schur(K - check * Hpressure, 9)
    ward = float(la.norm(Cpressure - S @ (S.T @ Cpressure @ S) @ S.T) / max(la.norm(Cpressure), 1e-30))
    pCoherent = min(pG, pA if pA is not None else float('inf'))
    ext = min(pCoherent, pM)
    ppatch = pred.get('p_patch', pred['p_pred'])
    return dict(model='frozen-elastic-Hill zero-load-corrector Ritz' if ritz else 'frozen-elastic-Hill phase-cell Galerkin', sigma_matrix=sigmam, p_G=pG, p_A=pA, p_matrix_sampled=pM, p_ext=ext, p_patch=ppatch, p_pred=min(ppatch, ext), predicted_branch='patch' if ppatch <= ext else ('effective-PD' if pCoherent == pG else 'effective-LE') if pCoherent <= pM else 'matrix-compact', p_Gamma_internal=pib, first_residual=res, zero_load_Hill_relative_error=zeroerr, constraint_eigenvalues_relative_Cm=Qi, phase_cell_energy=dict(thin=energy_i / e_total, matrix=energy_m / e_total, constraint=energy_q / e_total), macro_gradient=u[-9:].reshape(3, 3), phase_difference=u[-15:-9], acoustic_check_below_G=dict(pressure=check, **ac), pressure_rotation_relative_defect=ward, matrix_crystal_roots=modes, matrix_acoustic=ma)
if __name__ == '__main__':
    set_threads(4)
    stop, peak = memory_guard('r12_design', 9500000000.0)
    rows = []
    prefix = 'r12_two_branch' if '--complete' in sys.argv else 'r12_final_design' if '--final' in sys.argv else 'r12_ritz' if '--ritz' in sys.argv else 'r12_retrospective'
    for rnd in [9, 11]:
        for c in read(HERE / f'r{rnd}_protocol.json')['cases']:
            path = HERE / f"{prefix}_{c['net']}.json"
            if path.exists():
                out = read(path)
            else:
                pred = read(HERE / f"r{rnd}_prediction_{c['tag']}.json")
                out = dict(net=c['net'], atlas_class=c['atlas_class'], source_round=rnd, **predict(pred, ritz=any((k in sys.argv for k in ['--ritz', '--final', '--complete'])), matrix_acoustic=any((k in sys.argv for k in ['--final', '--complete']))))
                actual = read(HERE / f"r{rnd}_sample_{c['tag']}.json")
                out.update(actual=actual['first']['pressure'], old_ratio=pred['p_pred'] / actual['first']['pressure'], ratio=out['p_pred'] / actual['first']['pressure'], actual_mode=actual['mode_class'])
                dump(path, out)
            rows.append(out)
            dump(HERE / f'{prefix}.json', dict(rows=rows, complete=len(rows) == 46))
            print(c['net'], out['old_ratio'], out['ratio'], out['predicted_branch'], out['phase_cell_energy'], flush=True)
    stop.set()
