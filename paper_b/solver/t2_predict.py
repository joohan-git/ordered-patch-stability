from t2_environment import *
from t2_mechanics import geometry, sector, clamped, embed_patch, embed_crystal, centre_radius
import t2_cube as cube
import t2_shapes as shapes
import t2_group as group
from r9_hill import sphere_P, periodic_P, transfer
import r12_branch as branch

def predict(c):
    path = P / f"t2_prediction_{c['tag']}.json"
    if path.exists():
        return read(path)
    fc, g = crystal(c['net'], c['rin'], c['div'])
    force, Cp, _ = C.response_basis(fc)
    fm, _ = crystal(c['net'], c['rout'], c['div'])
    _, Cm, _ = C.response_basis(fm)
    spec = shapes.domain(fc.A, c['L'], c['shape'], c['Rf'])
    R = spec['R']
    centers = spec['centers']
    f = spec['fraction']
    if not shapes.nonoverlap(fc.A, c['L'], spec['H'], centers)['nonoverlap']:
        raise ValueError('Declared periodic domains overlap')
    center = (centers[0] - np.floor(centers[0])) @ fc.A
    axes = cube.axes_for(fc.A)
    sphere = c['shape'] != 'spheroid'
    angles = []
    prev = None
    angular_change = None
    for order in [128, 256, 512, 1024]:
        Ps = sphere_P(Cm, order) if sphere else shapes.isolated(Cm, spec['H'], order)
        h = transfer(Cp, Cm, (1 - f) * Ps, f)
        angular_change = None if prev is None else float(la.norm(h['sigma'] - prev) / la.norm(h['sigma']))
        angles.append(dict(order=order, s=h['s'], sigma=h['sigma'], relative_change=angular_change))
        prev = h['sigma']
        if order >= 256 and angular_change < 0.0001:
            break
    periodic = []
    prev = None
    change = None
    for cutoff in [24, 40, 64, 96, 144]:
        PL, meta = shapes.periodic(Cm, fc.A, c['L'], spec['H'], cutoff, Ps, centers)
        h = transfer(Cp, Cm, PL, f)
        change = None if prev is None else float(la.norm(h['sigma'] - prev) / la.norm(h['sigma']))
        periodic.append(dict(**meta, **h, relative_change=change, P=PL))
        prev = h['sigma']
        if cutoff >= 64 and change < 0.0001:
            break
    collective_h = h
    patch_transfers = []
    if c['shape'] == 'two_spheres':
        prev = None
        patch_change = None
        for cutoff in [24, 40, 64, 96, 144]:
            PL, meta = periodic_P(Cm, fc.A, c['L'], R, cutoff, Ps)
            h = transfer(Cp, Cm, PL, f / 2)
            patch_change = None if prev is None else float(la.norm(h['sigma'] - prev) / la.norm(h['sigma']))
            patch_transfers.append(dict(**meta, **h, relative_change=patch_change, P=PL))
            prev = h['sigma']
            if cutoff >= 64 and patch_change < 0.0001:
                break
    else:
        patch_change = change
    bn, V, pos = clamped(fc, force, R, center, h['T'], c)
    patch_load = bn['load'] / h['s']
    patch_h = h
    h = collective_h
    frozen = read(P / 't2_protocol_freeze.json')
    pred = dict(**c, R=R, centre=center, Cp=Cp, Cm=Cm, fraction=f, s_pred=h['s'], T_pred=h['T'], sigma_pred=h['sigma'], p_D=bn['load'], p_pred=patch_load, p_patch=patch_load, ball_nodes=bn, patch_transfer=patch_h, patch_periodic=patch_transfers, domain_spec=spec, interaction='Two-ball Fourier interference in collective P_L; inter-ball correction to each patch stress neglected' if c['shape'] == 'two_spheres' else 'Periodic single domain', angular=angles, periodic=periodic, quadrature_pass=angular_change < 0.0001 and change < 0.0001 and (patch_change < 0.0001), bloch_vectors=read(W / 'r12_protocol.json')['search']['bloch_vectors'], graph_sha256=sha(P / f"t2_graph_{c['net']}.json"), frozen_before_composite_build=True)

    def case_crystal(net, kind='web', radius=0.02):
        z, gg = crystal(net, c['rout'] if radius == 0.03 else c['rin'], c['div'])
        return (z, None, gg)
    branch.crystal = case_crystal
    capture = {}

    def profile(frame, event, arg):
        if event == 'return' and frame.f_code == branch.predict.__code__:
            capture.update({k: frame.f_locals[k] for k in ['K', 'H', 'K6', 'H6', 'B', 'C0', 'rawKm', 'rawHm', 'fm']})
    sys.setprofile(profile)
    try:
        ext = branch.predict(pred, fc, force, Cp)
    finally:
        sys.setprofile(None)
    pred.update(p_ext=ext['p_ext'], two_branch=ext, p_pred=ext['p_pred'], p_baseline=min(pred['p_patch'], ext['p_matrix_sampled']), predicted_branch=ext['predicted_branch'])
    geo = geometry(g, c)
    ops, audit = group.operations(geo, g)
    N = len(geo['all_pos'])
    winner = ext['predicted_branch']
    U = None
    E = None
    mode_info = {}
    if winner == 'patch':
        U = np.column_stack([embed_patch(V, pos, geo, j) for j in range(len(centers))])
        E = np.zeros((U.shape[1], 3, 3))
        mode_info['cluster_resolved'] = bn['cluster_resolved']
    elif winner == 'effective-PD':
        vals, vec = la.eigh(capture['H6'], capture['K6'])
        use = abs(1 / vals / ext['p_G'] - 1) <= 1e-06
        z = capture['B'] @ vec[:, use]
        E = z[-9:].T.reshape(-1, 3, 3)
    elif winner == 'effective-LE' or (ext['matrix_acoustic'] and ext['matrix_acoustic'].get('pressure') == ext['p_matrix_sampled']):
        if winner == 'effective-LE':
            pp = ext['p_A']
            K = capture['K']
            H = capture['H']
            C0 = capture['C0']
            tangent = branch.schur(K - pp * H, 9)
            n = C.acoustic_min(tangent, C0)['direction']
        else:
            pp = ext['p_matrix_sampled']
            K = capture['rawKm']
            H = capture['rawHm']
            C0 = branch.schur(K, 9)
            tangent = branch.schur(K - pp * H, 9)
            n = np.asarray(ext['matrix_acoustic']['at_root']['direction'])
        Rk = np.kron(np.eye(3), n[:, None])
        ev, vv = la.eigh(Rk.T @ tangent @ Rk, Rk.T @ C0 @ Rk)
        use = abs(ev) <= max(1e-08, abs(ev[0]) * 10)
        E = (Rk @ vv[:, use]).T.reshape(-1, 3, 3)
        E = (E + E.transpose(0, 2, 1)) / 2
        mode_info['acoustic_direction'] = n
    else:
        roots = [r for r in ext['matrix_crystal_roots'] if abs(r['pressure'] / ext['p_matrix_sampled'] - 1) <= 1e-06]
        if any((la.norm(np.asarray(r['k']) * c['L'] - np.rint(np.asarray(r['k']) * c['L'])) > 1e-08 for r in roots)):
            mode_info.update(sector='symmetry-breaking', prediction='bifurcation within 2%', reason='nonzero supercell translation character', roots=roots)
        else:
            vectors = []
            fm = capture['fm']
            for r in roots:
                k = np.asarray(r['k'])
                loads, vv = fm.eigen(k, 16, vectors=True)
                use = abs(loads / r['pressure'] - 1) <= 1e-06
                assert not use[-1], 'unresolved crystal mode cluster'
                vectors.append(embed_crystal(fm, vv[:, use], k, geo))
            U = np.column_stack(vectors)
            E = np.zeros((U.shape[1], 3, 3))
    if E is not None:
        mode_info.update(sector(U, E, ops, N))
        if winner == 'patch' and (not bn['cluster_resolved']):
            mode_info.update(sector='unresolved', prediction='unresolved')
        np.savez_compressed(P / f"t2_forecast_mode_{c['tag']}.npz", u=np.array([]) if U is None else U, E=E)
    other = [('patch', pred['p_patch']), ('effective-PD', ext['p_G']), ('effective-LE', ext['p_A']), ('matrix-compact', ext['p_matrix_sampled'])]
    ties = [name for name, p in other if p is not None and abs(p / pred['p_pred'] - 1) <= 1e-06]
    if len(ties) > 1:
        mode_info.update(sector='unresolved', prediction='unresolved', reason='cross-branch tie', tied_branches=ties)
    pred['symmetry'] = dict(**mode_info, group_audit=audit, group_order=len(ops))
    freeze(path, pred)
    print('PREDICTION', c['tag'], pred['p_pred'], winner, pred['symmetry']['sector'], pred['quadrature_pass'], flush=True)
    return pred
if __name__ == '__main__':
    tag = sys.argv[1]
    c = next((c for c in read(P / 't2_draw.json')['cases'] if c['tag'] == tag))
    start = time.perf_counter()
    cpu = time.process_time()
    stop, peak = guard('prediction_' + tag)
    try:
        predict(c)
    except Exception:
        raise
    finally:
        stop.set()
