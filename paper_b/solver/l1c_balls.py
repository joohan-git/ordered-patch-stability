from l1c_crystals import *
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from computations.common.condensed_factor import CondensedFactor
from computations.validation.beam_validation import ConsistentAtlas
from types import SimpleNamespace
_lean_source = (WT / 'r3_common.py').read_text(encoding='utf8')
_lean_class = next((n for n in ast.parse(_lean_source).body if isinstance(n, ast.ClassDef) and n.name == 'LeanFactor'))
exec(compile(ast.Module(body=[_lean_class], type_ignores=[]), str(WT / 'r3_common.py'), 'exec'), globals())
os.environ['R2_MAXDOF'] = '10000000'
_ball_path = WT / 'r2_compact.py'
_ball_source = _ball_path.read_text(encoding='utf8')
_ball_node = next((n for n in ast.parse(_ball_source).body if isinstance(n, ast.FunctionDef) and n.name == 'ball'))
exec(compile(ast.Module(body=[_ball_node], type_ignores=[]), str(_ball_path), 'exec'), globals())

def layout(f, R):
    nj = len(f.data['frac'])
    lim = np.ceil(R * la.norm(la.inv(f.A), axis=0) + np.max(abs(f.frac), axis=0) + 3).astype(int)
    dims = 2 * lim + 1
    cells = np.array(list(itertools.product(*[range(-a, a + 1) for a in lim])), dtype=np.int32)
    free = la.norm((cells[:, None, :] + f.frac[None, :, :]) @ f.A, axis=2) < R
    ix = np.full(free.shape, -1, np.int32)
    jj = np.where(free[:, :nj])
    mm = np.where(free[:, nj:])
    mm = (mm[0], mm[1] + nj)
    ix[jj] = np.arange(len(jj[0]))
    ix[mm] = len(jj[0]) + np.arange(len(mm[0]))
    N = 6 * int(free.sum())
    njd = 6 * len(jj[0])
    pieces = []
    count = 0
    for e, G in zip(f.elements, f.Gm):
        i = ix[:, e['i']]
        shifted = cells + e['shift'] + lim
        valid = np.all((shifted >= 0) & (shifted < dims), axis=1)
        j = np.full(len(cells), -1, np.int32)
        j[valid] = ix[np.ravel_multi_index(shifted[valid].T, dims), e['j']]
        for aa, bb, a, b in [(i, i, 0, 0), (j, j, 6, 6), (i, j, 0, 6), (j, i, 6, 0)]:
            K = e['K'][a:a + 6, b:b + 6]
            Hh = -G[a:a + 6, b:b + 6]
            nz = np.where(abs(K) + abs(Hh) > 1e-25)
            use = (aa >= 0) & (bb >= 0)
            count += int(use.sum()) * len(nz[0])
            pieces.append((aa[use], bb[use], nz, K[nz], Hh[nz]))
    return (N, njd, count, pieces)

def assemble(N, count, pieces):
    rr = np.empty(count, np.int32)
    cc = rr.copy()
    kv = np.empty(count)
    hv = kv.copy()
    start = 0
    for a, b, nz, k, h in pieces:
        stop = start + len(a) * len(k)
        rr[start:stop] = (6 * a[:, None] + nz[0]).ravel()
        cc[start:stop] = (6 * b[:, None] + nz[1]).ravel()
        kv[start:stop] = np.broadcast_to(k, (len(a), len(k))).ravel()
        hv[start:stop] = np.broadcast_to(h, (len(a), len(k))).ravel()
        start = stop
    assert start == count
    K = sp.coo_matrix((kv, (rr, cc)), shape=(N, N)).tocsc()
    Hh = sp.coo_matrix((hv, (rr, cc)), shape=(N, N)).tocsc()
    K.eliminate_zeros()
    Hh.eliminate_zeros()
    return (K, Hh)

def job(f, R, p_h, prev=None):
    cpu = time.process_time()
    wall = time.perf_counter()
    avail = psutil.virtual_memory().available
    base = PROC.memory_info().rss
    N, nj, raw, pieces = layout(f, R)
    factor_bytes = 100000000 if prev is None else 24 * prev['factor_nnz'] * (N / prev['ndof']) ** 1.5
    predicted = base + max(80 * raw, 48 * raw + factor_bytes + 8 * N * 32)
    budget = min(2800000000, avail / 2, avail - 2000000000)
    pre = dict(R=R, ndof=N, joint_dof=nj, raw_entries=raw, predicted_bytes=predicted, budget_bytes=budget, factor_prediction_bytes=factor_bytes)
    dump(f'l1c_ball_preflight_{f.name}_R{R:g}.json', pre)
    if predicted > budget:
        return dict(**pre, status='preflight_memory_limit')
    K, Hh = assemble(N, raw, pieces)
    del pieces
    gc.collect()
    if R == 6:
        Kold, Hold, nold = ball(f, R)
        assert nold == nj
        dk = sp.linalg.norm(K - Kold) / sp.linalg.norm(Kold)
        dh = sp.linalg.norm(Hh - Hold) / sp.linalg.norm(Hold)
        assert max(dk, dh) < 1e-13, (dk, dh)
        del Kold, Hold
        gc.collect()
    fac = LeanFactor(K, nj, 6)
    nnz = int(fac.factor.nnz)
    inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=float)
    vals, V = sla.eigsh(Hh, k=1, M=K, Minv=inv, which='LA', tol=3e-10, maxiter=8000, ncv=28, v0=np.random.default_rng(20261201).normal(size=N))
    load = float(1 / vals[0])
    v = V[:, 0]
    kv = K @ v
    hv = Hh @ v
    res = float(la.norm(kv - load * hv) / (la.norm(kv) + abs(load) * la.norm(hv)))
    assert res < 1e-07, res
    mem = PROC.memory_info()
    return dict(**pre, status='complete', pressure=load, normalized_pressure=load / p_h, residual=res, factor_nnz=nnz)

def main_balls():
    manifest = read(P / 'r7_graph_manifest.json')
    if isinstance(manifest, dict):
        manifest = manifest['graphs']
    out = dict(nets={})
    for name in ['ncj', 'oof']:
        g = next((g for g in manifest if g['name'] == name))
        old = read(H / f'l1b_size_{name}.json')
        fit = old['fits']['3']
        f = ConsistentFrame(name, 0.02, 2, hydrate(g, True))
        at = ConsistentAtlas(f)
        p_h = at.pd(True)['load'] * at.p0
        force, C, _ = response_basis(f)
        crystal_file = H / f'l1c_ball_crystal_{name}.json'
        if crystal_file.exists():
            cr = read(crystal_file)
        else:
            cr = search(f, force, -np.eye(3), [r['k'] for r in old['cutoffs'].values()])
            cr.update(net=name, p_h=p_h, normalized_pressure=cr['pressure'] / p_h)
            dump(crystal_file.name, cr)
        set_stress(f, force, -np.eye(3))
        net = dict(p_h=p_h, crystal=cr, old_fit=fit, b_over_a=fit['b'] / fit['a'], rows=[])
        prev = None
        down = False
        out['nets'][name] = net
        radii = [6, 8, 10, 12, 16, 20] + [20 * 1.25 ** i for i in range(1, 9)]
        for R in radii:
            fn = f'l1c_ball_{name}_R{R:g}.json'
            try:
                row = read(H / fn) if (H / fn).exists() else None
                if row is None or row['status'] == 'failed':
                    row = job(f, R, p_h, prev)
                if row['status'] == 'complete':
                    row.update(net=name, old_fit_prediction=fit['a'] + fit['b'] / R ** 2, ratio_to_acoustic=row['pressure'] / cr['pressure'])
                    row['relative_to_old_fit'] = row['normalized_pressure'] / row['old_fit_prediction'] - 1
                    if R == 6:
                        old6 = next((r for r in old['rows'] if r['R'] == 6))
                        row['reproduction_relative_error'] = row['normalized_pressure'] / old6['rho'] - 1
                        assert abs(row['reproduction_relative_error']) < 1e-06
                    prior = [r for r in net['rows'] if r.get('status') == 'complete']
                    row['downturn'] = row['relative_to_old_fit'] <= -0.03 and bool(prior) and (row['pressure'] < prior[-1]['pressure'])
                    prev = row
                dump(fn, row)
            except Exception:
                row = dict(net=name, R=R, status='failed', error='Numerical calculation failed; rerun to inspect the exception.')
                dump(fn, row)
            net['rows'].append(row)
            dump('l1c_balls.json', out)
            print('BALL', name, R, row['status'], row.get('normalized_pressure'), flush=True)
            gc.collect()
            if row['status'] != 'complete':
                break
            if row['ratio_to_acoustic'] <= 1.1:
                break
            if down:
                break
            if row['downturn']:
                down = True
        completed = [r for r in net['rows'] if r['status'] == 'complete']
        net['largest_completed_R'] = max((r['R'] for r in completed), default=None)
        net['downturn_seen'] = any((r['downturn'] for r in completed))
        net['near_recovery'] = any((r['ratio_to_acoustic'] <= 1.1 for r in completed))
        dump('l1c_balls.json', out)
        del f, at
        gc.collect()
    out['sources'] = SOURCES
    dump('l1c_balls.json', out)
if __name__ == '__main__':
    main_balls()
