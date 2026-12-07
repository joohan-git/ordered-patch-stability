from r7_common import *
from r4_common import BinaryFrame
from r3_operator import geometry
import argparse

def centre_radius(data, L, Rf):
    A = data['A']
    h = 1 / la.norm(la.inv(A), axis=0)
    cells = np.array(list(np.ndindex(L, L, L)))
    c = np.full(3, L / 2)
    if la.norm(((cells + 0.5 - c + L / 2) % L - L / 2) @ A, axis=1).min() > 0.22 * L * h.min():
        c += 0.5
    return (float(Rf * L * h.min()), (c - np.floor(c)) @ A)

def path_ball(name, kind, R, centre, T, rule='patch'):
    f, at, g = crystal(name, kind)
    force, C, check = response_basis(f)
    ef = np.einsum('b,bel->el', S.T @ np.asarray(T).ravel(), force)
    f.Gm = list(batch_geo(np.array([e['b'] - e['a'] for e in f.elements]), ef))
    b = ball_solve(f, R, centre, rule)
    b['pressure'] = b['load']
    return b

def calibration(f, fc, R):
    force, C, check = response_basis(fc)
    _, masks = IC.element_windows(f, [1.0, 1.5, 2.0, 2.5, 3.0])
    out = []
    for rad, mask in masks.items():
        soft = f.parent_slender[f.parents] == 0.02
        if not mask.any() or not np.all(soft[mask]):
            continue
        counts = np.bincount(f.element_type[mask], minlength=len(fc.elements))
        M = window_calibration(fc, force, counts)
        sig = IC.window_stress(f, mask) / f.p0
        true = (S @ la.solve(M, S.T @ sig.ravel())).reshape(3, 3)
        s = -np.trace(true) / 3
        out.append(dict(radius=rad, s=s, T=true / s, sigma=true, window_response_condition=float(np.linalg.cond(M))))
    assert any((w['radius'] == 2.0 for w in out)), 'primary r2 window not entirely soft'
    return dict(windows=out, primary=next((w for w in out if w['radius'] == 2.0)), self_check=check)

def run(index):
    protocol = read(HERE / 'r7_heldout_protocol.json')
    c = protocol['cases'][index]
    name = c['net']
    L = c['L']
    kind = c['graph']
    tag = f'heldout_{index}'
    set_threads(4)
    stop, peak = memory_guard('r7_' + tag, 9500000000)
    start = time.perf_counter()
    fc, at, g = crystal(name, kind)
    force, Cp, check = response_basis(fc)
    if c.get('conditional'):
        rng = np.random.default_rng(c['seed'])
        origin = rng.random(3)
        soft = rng.random((L, L, L)) < 0.25
        R = c['R']
        centre = np.zeros(3)
        pos, dofs, delta, ed, nd, typ = geometry(L, 2)
        mid = pos[dofs[::2, 0] // 6] + delta[::2] @ la.inv(fc.A)
        blocks = np.floor(mid - origin).astype(int) % L
        forced = np.zeros_like(soft)
        forced[tuple(blocks[ed[::2] <= R].T)] = True
        gp = HERE / f'r7_geometry_{tag}.json'
        freeze(gp, dict(**c, origin=origin.tolist(), background_soft=soft.astype(int).tolist(), forced=forced.astype(int).tolist(), conditioned=(soft | forced).astype(int).tolist()))
        background = BinaryFrame(soft, origin)
        Cm = background.C.copy()
        del background
        gc.collect()
    else:
        fm, am, gm = crystal(name, kind, 0.03)
        _, Cm, _ = response_basis(fm)
        del fm, am
        R, centre = centre_radius(fc.data, L, c['Rf'])
    vol = L ** 3 * abs(la.det(fc.A))
    fraction = 4 * np.pi * R ** 3 / (3 * vol)
    preds = []
    for n in protocol['quadrature']:
        h = IC.sphere_transfer(Cp, Cm, n)
        B = np.array(h['transfer'])
        far = la.solve((1 - fraction) * np.eye(6) + fraction * B, [-1.0, -1.0, -1.0, 0, 0, 0])
        sig = (S @ (B @ far)).reshape(3, 3)
        s = -np.trace(sig) / 3
        preds.append(dict(order=n, s=s, T=sig / s, sigma_patch=sig, sigma_far=(S @ far).reshape(3, 3), B=B, s_dilute=h['s']))
    qerr = la.norm(np.array(preds[-1]['sigma_patch']) - preds[-2]['sigma_patch']) / la.norm(preds[-1]['sigma_patch'])
    h = preds[-1]
    b = path_ball(name, kind, R, centre, h['T'], 'patch')
    bn = path_ball(name, kind, R, centre, h['T'], 'nodes')
    pp = HERE / f'r7_prediction_{tag}.json'
    pred = dict(c)
    pred.update(R=R, centre=centre.tolist(), tag=tag, rule='patch actual soft-member spherical set; conditional nominal guaranteed sphere ignores forced halo', Cp=Cp.tolist(), Cm=Cm.tolist(), fraction=fraction, Hill=preds, quadrature_relative_change=qerr, quadrature_pass=qerr <= 0.0001, s_Hill=h['s'], T_Hill=h['T'], p_D=b['pressure'], p_D_nodes=bn['pressure'], p_patch=b['pressure'] / h['s'], ball=b, ball_nodes=bn, p_PD_hydro=at.pd(True)['bound'] * at.p0, bloch_vectors=protocol['bloch_vectors'], frozen_before_inclusion_eigensolve=True)
    freeze(pp, json.loads(json.dumps(pred, default=RC.plain)))
    print('PREDICTION', tag, 'R', R, 's', h['s'], 'p', pred['p_patch'], 'quadrature', qerr, flush=True)
    if c.get('conditional'):
        f = BinaryFrame(soft | forced, origin)
        f.R = R
        f.patch_cells = f.distance(f.cells + 0.5) <= R
        f.far_cells = f.distance(f.cells + 0.5) > R + max(f.data['lengths'])
        f.preload('pressure')
        info = dict(ndof=f.ndof)
    else:
        graph_setup(name, kind)
        f, info = IC.build(name, L, c['Rf'])
    cal = calibration(f, fc, R)
    p = cal['primary']
    bm = path_ball(name, kind, R, centre, p['T'], 'patch')
    mp = HERE / f'r7_measured_preload_{tag}.json'
    freeze(mp, json.loads(json.dumps(dict(calibration=cal, p_D_measured_T=bm, preload_residual=f.pre['residual'], frozen_before_inclusion_eigensolve=True), default=RC.plain)))
    out = dict(tag=tag, net=name, L=L, graph=kind, family='heldout', seed=c.get('seed'), build=info, measured_s=p['s'], s_estimator='six-component calibrated central radius2 window', measured_T=p['T'], p_D_measured_T=bm['pressure'], Hill_s_relative_error=h['s'] / p['s'] - 1, Hill_tensor_relative_error=la.norm(np.array(h['sigma_patch']) - p['sigma']) / la.norm(p['sigma']), normalized_path_relative_error=la.norm(np.array(h['T']) - p['T']) / la.norm(p['T']))
    solve_inclusion(f, out, pp)
    stop.set()
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('index', type=int)
    a = ap.parse_args()
    run(a.index)
