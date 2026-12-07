from r2_frame import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def segment_dist(P, Q, R, S):
    u = Q - P
    v = S - R
    w = P - R
    a = np.einsum('ij,ij->i', u, u)
    b = np.einsum('ij,ij->i', u, v)
    cc = np.einsum('ij,ij->i', v, v)
    d = np.einsum('ij,ij->i', u, w)
    e = np.einsum('ij,ij->i', v, w)
    den = a * cc - b * b
    ss = np.divide(b * e - cc * d, den, out=np.zeros_like(den), where=den > 1e-20)
    tt = np.divide(a * e - b * d, den, out=np.zeros_like(den), where=den > 1e-20)
    inside = (den > 1e-20) & (ss >= 0) & (ss <= 1) & (tt >= 0) & (tt <= 1)
    dist = np.where(inside, np.einsum('ij,ij->i', w + ss[:, None] * u - tt[:, None] * v, w + ss[:, None] * u - tt[:, None] * v), np.inf)
    for X, Y, Z in [(P, R, S), (Q, R, S), (R, P, Q), (S, P, Q)]:
        z = Z - Y
        xy = X - Y
        t = np.clip(np.einsum('ij,ij->i', xy, z) / np.einsum('ij,ij->i', z, z), 0, 1)
        delta = xy - t[:, None] * z
        dist = np.minimum(dist, np.einsum('ij,ij->i', delta, delta))
    return np.sqrt(np.maximum(dist, 0))

def clearance(m, x, samples=8):
    f = m.f
    u = m.element_displacements(x)
    F = np.eye(3) + np.einsum('a,aij->ij', x[-6:], f.basis)
    ref = f.posfrac[f.dofs[:, 0] // 6] @ f.A
    start = ref @ F.T + u[:, :3]
    chord = f.delta + u[:, 6:9] - u[:, :3]
    end = start + chord
    length = la.norm(chord, axis=1)
    normal = f.delta / la.norm(f.delta, axis=1)[:, None]
    ta = Rotation.from_rotvec(u[:, 3:6]).apply(normal) * length[:, None]
    tb = Rotation.from_rotvec(u[:, 9:12]).apply(normal) * length[:, None]
    t = np.linspace(0, 1, samples + 1)
    h01 = 3 * t * t - 2 * t ** 3
    h10 = t - 2 * t * t + t ** 3
    h11 = -t * t + t ** 3
    xyz = start[:, None, :] + h01[None, :, None] * chord[:, None, :] + h10[None, :, None] * ta[:, None, :] + h11[None, :, None] * tb[:, None, :]
    P = xyz[:, :-1].reshape(-1, 3)
    Q = xyz[:, 1:].reshape(-1, 3)
    mid = (P + Q) / 2
    box = f.L * f.A @ F.T
    wrap = np.floor(mid @ la.inv(box)) @ box
    P -= wrap
    Q -= wrap
    mid -= wrap
    parent = np.repeat(f.parents, samples)
    radii = np.repeat(np.sqrt(f.areas / np.pi), samples)
    joints = np.c_[f.dofs[::f.div, 0] // 6, f.dofs[f.div - 1::f.div, 6] // 6]
    images = np.array(list(itertools.product([-1, 0, 1], repeat=3))) @ box
    allmid = (mid[None, :, :] + images[:, None, :]).reshape(-1, 3)
    tree = cKDTree(allmid)
    cutoff = float(la.norm(Q - P, axis=1).max() + 2 * radii.max() + 0.025)
    best = (np.inf, None)
    count = 0
    n = len(mid)
    for lo in range(0, n, 2048):
        hi = min(n, lo + 2048)
        lists = tree.query_ball_point(mid[lo:hi], cutoff, workers=1)
        counts = np.array([len(z) for z in lists])
        ii = np.repeat(np.arange(lo, hi), counts)
        raw = np.concatenate(lists).astype(int)
        jj = raw % n
        imageid = raw // n
        pp = parent[ii]
        qq = parent[jj]
        keep = (ii < jj) & (pp != qq)
        for a, b in itertools.product([0, 1], repeat=2):
            keep &= joints[pp, a] != joints[qq, b]
        ii = ii[keep]
        jj = jj[keep]
        imageid = imageid[keep]
        if not len(ii):
            continue
        dist = segment_dist(P[ii], Q[ii], P[jj] + images[imageid], Q[jj] + images[imageid])
        gaps = dist - radii[ii] - radii[jj]
        j = int(np.argmin(gaps))
        count += len(ii)
        if gaps[j] < best[0]:
            best = (float(gaps[j]), dict(distance=float(dist[j]), radius_sum=float(radii[ii[j]] + radii[jj[j]]), parents=[int(parent[ii[j]]), int(parent[jj[j]])], segments=[int(ii[j]), int(jj[j])]))
    return dict(minimum_clearance=best[0] if np.isfinite(best[0]) else None, closest=best[1], candidate_pairs=count, screen_clearance_lower_bound=best[0] if np.isfinite(best[0]) else 0.025, samples_per_element=samples, cutoff=cutoff, J=la.det(F), cell_stretches=la.eigvalsh(F))

def run(div):
    tag = f'mab_L8_d{div}'
    stop, peak = guard(tag + '_clearance')
    t = time.perf_counter()
    m = Frame(name='mab', L=8, div=div, uniform=None)
    src = json.loads((env.HERE / f'r2_{tag}.json').read_text())
    onset = json.loads((env.HERE / f'r2_{tag}_sampled_onset.json').read_text())
    rows = [next((r for r in src['rows'] if r['kind'] == 'path' and r['amplitude'] == a)) for a in [0.05, 0.5, 0.75, 0.8, 0.85]]
    rows += [onset['critical']]
    out = dict(rows=[], failures=[])
    try:
        pc = src['linear_pressures'][0]
        near = min(src['rows'], key=lambda r: abs(r['p'] - pc))
        xx, K, dd, info = m.solve(pc, np.load(env.HERE / near['checkpoint'])['x'], tol=2e-09)
        ev, V, er = m.eigen(K, count=2, tol=1e-09)
        c = np.array(src['amplitude_cell_vector'])
        out['at_linear_pressure'] = dict(p=pc, amplitude=float(c @ xx[-6:]), linear_preload_amplitude=float(c @ (m.f.S.T @ m.f.pre['strain'].ravel()) * pc / m.f.p0), eta=ev, eigen_residual=er, solve=info, J=dd['volume'] / m.f.volume, cell_strain=np.einsum('a,aij->ij', xx[-6:], m.f.basis), max_rotation=float(la.norm(dd['u'][:, 3:6], axis=1).max()))
        del K, dd, V
        state = np.load(env.HERE / onset['critical']['checkpoint'])
        _, rr, KK, dd = m.evaluate(state['x'], float(state['p']))
        k = state['k']
        v = state['mode']
        A = m.f.assemble(dd['ke'], k) if k.size else KK
        A0 = m.f.assemble(m.f.Ke, k) if k.size else m.K0
        out['mode_recovery_check'] = dict(full_Bloch_tangent_action_over_K0=float(la.norm(A @ v) / la.norm(A0 @ v)), full_Bloch_Rayleigh=float(np.vdot(v, A @ v).real / np.vdot(v, A0 @ v).real))
        assert out['mode_recovery_check']['full_Bloch_tangent_action_over_K0'] < 0.0001
        del rr, KK, dd, A, A0
        for r in rows:
            x = np.load(env.HERE / r['checkpoint'])['x']
            data = clearance(m, x)
            row = dict(a=r.get('amplitude', r.get('a')), p=r['p'], **data)
            out['rows'].append(row)
            env.dump(f'r2_{tag}_clearance.json', out)
            log('r2_clearance', tag=tag, **row)
    except Exception as exc:
        out['failures'].append(dict(error=repr(exc)))
        raise
    finally:
        out.update()
        env.dump(f'r2_{tag}_clearance.json', out)
        stop.set()
if __name__ == '__main__':
    run(int(sys.argv[1]))
