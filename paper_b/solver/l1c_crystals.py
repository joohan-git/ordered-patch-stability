import threading
import os, sys, ast, json, time, hashlib, itertools, gc, traceback, ctypes
from pathlib import Path
H = Path(__file__).resolve().parent
P = Path(__file__).resolve().parent
WT = Path(__file__).resolve().parent
RT = Path(__file__).resolve().parent
THREADS = ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
for k in THREADS:
    os.environ[k] = '1'
sys.dont_write_bytecode = True
for k in ['K08_CACHE', 'K08_OUTPUT', 'K08_S1_WORK', 'NUMBA_CACHE_DIR']:
    os.environ[k] = str(H / 'l1c_cache')
(H / 'l1c_cache').mkdir(exist_ok=True)
sys.path[:0] = [str(Path(os.environ['K08_RELEASE'])), str(RT)]
SOURCES = {}

def funcs(path, names, replace=None):
    raw = path.read_bytes()
    s = raw.decode('utf-8-sig')
    if replace:
        s = s.replace(*replace)
    nodes = [n for n in ast.parse(s).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names), (path, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), globals())
funcs(H / 'l1a_run.py', ['memory_limit'], ('3_800_000_000', '3_000_000_000'))
JOB = None
import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize, brentq
import gemmi, psutil
from computations.validation.beam_validation import ConsistentFrame
from computations.atlas.edge_center_atlas import sym_basis
from computations.common.sparse_frames import batch_geo
S = sym_basis(3)
BASIS = S.T.reshape(6, 3, 3)
funcs(WT / 'r3_common.py', ['response_basis'])
funcs(H / 'l1a_run.py', ['set_stress'])
funcs(H / 'l1b_run.py', ['hydrate', 'wrap', 'representative', 'grid'])
funcs(WT / 'r2_common.py', ['directions'])
funcs(WT / 'r12_branch.py', ['schur'])
funcs(P / 'fast_bloch.py', ['install'])
PROC = psutil.Process()
DIR26 = np.array([v for v in itertools.product([-1, 0, 1], repeat=3) if any(v)], float)
DIR26 /= la.norm(DIR26, axis=1)[:, None]

def read(p):
    p = Path(p)
    b = p.read_bytes()
    return json.loads(b.decode('utf-8-sig'))

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(str(type(x)))

def dump(name, d):
    assert name.startswith('l1c_')
    p = H / name
    tmp = p.with_suffix('.tmp')
    payload = json.dumps(d, indent=2, default=plain, allow_nan=False) + '\n'
    for attempt in range(20):
        try:
            tmp.write_text(payload, encoding='utf8')
            tmp.replace(p)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)

def unique_seeds(scored, n=6, separation=0.12):
    seeds = []
    for v, k in sorted(scored, key=lambda x: x[0]):
        if all((min(la.norm(wrap(k - z)), la.norm(wrap(k + z))) > separation for z in seeds)):
            seeds.append(np.array(k))
        if len(seeds) >= n:
            break
    return seeds

def search(f, force, T, extras, acdirs=()):
    start = time.process_time()
    set_stress(f, force, T)
    direct = f.eigen
    checks = install(f)
    cache = {}
    runs = []
    audits = []
    gamma = float(f.eigen([0, 0, 0], 1)[0])
    scale = gamma

    def guard():
        return (threading.Event(), [0])

    def value(k):
        guard()
        k = wrap(k)
        norm = la.norm(k)
        if norm < 0.0025 * (1 - 1e-10):
            return 10000.0 + 10000.0 * (0.0025 - norm)
        key = tuple(np.round(representative(k), 11))
        if key not in cache:
            cache[key] = float(f.eigen(k, 1)[0]) / scale
        return cache[key]
    extra = [wrap(k) for k in extras if la.norm(wrap(k)) >= 0.0025 * (1 - 1e-10)]
    for n in acdirs:
        if n is not None:
            k = f.A @ np.asarray(n)
            k /= la.norm(k)
            extra.extend([k * 0.025, k * 0.0025])
    base = grid(4) + grid(6) + extra + list(DIR26 * 0.025) + list(DIR26 * 0.0025)
    scored = [(value(k), k) for k in base]
    best = min(scored, key=lambda x: x[0])

    def refine(seeds, label):
        nonlocal best
        for k in seeds:
            o = minimize(value, k, method='Nelder-Mead', options=dict(maxfev=450, xatol=2e-06, fatol=1e-08))
            v = value(o.x)
            runs.append(dict(stage=label, success=bool(o.success), value=v * scale, k=wrap(o.x), evaluations=o.nfev))
            if v < best[0]:
                best = (v, wrap(o.x))
    refine(unique_seeds(scored), 'grid4_6')
    for order in [8, 10, 12]:
        before = best[0]
        rr = [(value(k), k) for k in grid(order)]
        low = min(rr, key=lambda x: x[0])
        improve = max(0.0, 1 - low[0] / before)
        if low[0] < best[0]:
            best = low
        if improve > 1e-05:
            refine(unique_seeds(rr, 4), 'grid' + str(order))
        audits.append(dict(order=order, grid_min=low[0] * scale, grid_relative_improvement=improve, refined_min=best[0] * scale))
        if order == 8 and improve <= 1e-05:
            break
        if order == 10 and improve <= 0.0001:
            break
    finite = float(best[0] * scale)
    bk = np.array(best[1])
    f.affine_matrices()
    K, HH = (f.affineK, f.affineH)
    C0 = schur(K, 9)
    upper = min(gamma, finite) * (1 - 2e-06)
    dirs = np.vstack([directions(20000), DIR26])
    extra_dirs = []
    for n in acdirs:
        if n is not None:
            extra_dirs.append(np.asarray(n) / la.norm(n))
    for _, k in sorted(scored, key=lambda z: z[0])[:30] + [(best[0], bk)]:
        if la.norm(k) < 0.06:
            n = la.solve(f.A, k)
            extra_dirs.append(n / la.norm(n))
    if extra_dirs:
        dirs = np.vstack([dirs, np.array(extra_dirs)])
    ac_evals = []
    last_dirs = []

    def sphere_setup(dd):
        q0 = np.einsum('ajbl,nj,nl->nab', C0.reshape(3, 3, 3, 3), dd, dd)
        return (la.norm(dd, axis=1), np.linalg.inv(np.linalg.cholesky(q0)))
    _, Linv = sphere_setup(dirs)

    def ac(p, dd=dirs, li=Linv, record=True):
        guard()
        C = schur(K - p * HH, 9)
        q = np.einsum('ajbl,nj,nl->nab', C.reshape(3, 3, 3, 3), dd, dd)
        vals = np.linalg.eigvalsh(li @ q @ li.transpose(0, 2, 1))[:, 0]
        ix = np.argsort(vals)
        seeds = []
        for i in ix:
            if all((abs(float(dd[i] @ n)) < 0.995 for n in seeds)):
                seeds.append(dd[i])
            if len(seeds) == 6:
                break
        seeds += last_dirs[-2:]
        low = (float(vals[ix[0]]), dd[ix[0]])

        def fun(n):
            n = n / la.norm(n)
            B = np.kron(np.eye(3), n[:, None])
            return float(la.eigvalsh(B.T @ C @ B, B.T @ C0 @ B, check_finite=False)[0])
        for n in seeds:
            o = minimize(fun, n, method='Nelder-Mead', options=dict(maxiter=250, xatol=2e-08, fatol=2e-11))
            if o.fun < low[0]:
                low = (float(o.fun), o.x / la.norm(o.x))
        last_dirs.append(low[1])
        out = dict(pressure=p, value=low[0], direction=low[1], dense_min=float(vals[ix[0]]), directions=len(dd))
        if record:
            ac_evals.append(out)
        return out
    au = ac(upper)
    acoustic = dict(censored=True, lower_bound=upper, at_bound=au)
    if au['value'] <= 0:
        root = brentq(lambda p: ac(p)['value'], 0, upper, xtol=upper * 1e-10, rtol=1e-10)
        ar = ac(root)
        d80 = np.vstack([directions(80000), DIR26] + ([np.array(extra_dirs)] if extra_dirs else []))
        _, li80 = sphere_setup(d80)
        a80 = ac(root, d80, li80)
        if a80['value'] < -1e-08:
            root = brentq(lambda p: ac(p, d80, li80)['value'], 0, root, xtol=upper * 1e-10, rtol=1e-10)
            a80 = ac(root, d80, li80)
        acoustic = dict(censored=False, pressure=root, at_root=a80, grid20_at_root=ar)
    else:
        d80 = np.vstack([directions(80000), DIR26] + ([np.array(extra_dirs)] if extra_dirs else []))
        _, li80 = sphere_setup(d80)
        a80 = ac(upper, d80, li80)
        if a80['value'] <= 0:
            root = brentq(lambda p: ac(p, d80, li80)['value'], 0, upper, xtol=upper * 1e-10, rtol=1e-10)
            acoustic = dict(censored=False, pressure=root, at_root=ac(root, d80, li80), grid20_at_bound=au)
        else:
            acoustic['dense80_at_bound'] = a80
    sectors = {'O': gamma, 'B': finite}
    if not acoustic['censored']:
        sectors['A'] = acoustic['pressure']
    winner = min(sectors, key=sectors.get)
    threshold = min(sectors.values())
    ties = [k for k, v in sectors.items() if v / threshold <= 1.003]
    checkk = np.zeros(3) if gamma <= finite else bk
    values, U = direct(checkk, 1, True)
    Kk = f.assemble([e['K'] for e in f.elements], checkk)
    Hk = -f.assemble(f.Gm, checkk)
    u = U[:, 0]
    kv = Kk @ u
    hv = Hk @ u
    res = float(la.norm(kv - values[0] * hv) / (la.norm(kv) + abs(values[0]) * la.norm(hv)))
    rel = abs(float(values[0]) / min(gamma, finite) - 1)
    assert rel < 1e-06 and res < 1e-07, (rel, res)
    small = []
    n = acoustic.get('at_root', acoustic.get('at_bound'))['direction']
    kn = f.A @ n
    kn /= la.norm(kn)
    for rad in [0.025, 0.0025, 0.001]:
        small.append(dict(norm=rad, k=kn * rad, pressure=float(f.eigen(kn * rad, 1)[0])))
    if not acoustic['censored']:
        assert threshold <= min((x['pressure'] for x in small)) * (1 + 1e-05)
    assert threshold <= min(cache.values()) * scale * (1 + 1e-06)
    mem = PROC.memory_info()
    result = dict(pressure=threshold, sectors=sectors, winner=winner, ties=ties, bloch_k=bk, acoustic=acoustic, small_k=small, direct_check=dict(k=checkk, pressure=float(values[0]), root_relative_error=rel, residual=res), audits=audits, optimizer_runs=runs, search_converged=not (audits[-1]['order'] == 12 and audits[-1]['grid_relative_improvement'] > 0.0001), acoustic_evaluations=ac_evals, cached_bloch_evaluations=len(cache), fast_matrix_checks=checks, dof=f.ndof)
    f.eigen = direct
    return result

def main():
    import csv
    rows = list(csv.DictReader((H / 'l1a_rows.csv').open()))
    wanted = sys.argv[1:]
    rows = [r for r in rows if not wanted or r['net'] in wanted]
    cpu = time.process_time()
    wall = time.perf_counter()
    done = []
    dump('l1c_execution.json', dict(status='running'))
    for r in rows:
        old = read(H / f"l1a_case_{r['tag']}.json")
        p = read(P / old['source'])
        exp = 't1' if r['condition'] in 'ABC' else 't2'
        g = read(RT / f"{exp}_graph_{r['net']}.json")
        prev = read(H / f"l1b_case_{r['tag']}.json")
        sigma = np.array(p['two_branch']['sigma_matrix'])
        balance = (-np.eye(3) - p['fraction'] * np.array(p['sigma_pred'])) / (1 - p['fraction'])
        assert la.norm(sigma - balance) < 1e-08
        soft = p.get('patch_transfer', dict(s=p['s_pred'], T=p['T_pred']))
        sm = -np.trace(sigma) / 3
        for phase, alpha, T, s in [('soft', p['rin'], np.array(soft['T']), soft['s']), ('matrix', p['rout'], sigma / sm, sm)]:
            for path, stress in [('hydro', -np.eye(3)), ('tensor', T)]:
                filename = f"l1c_crystal_{r['tag']}_{phase}_{path}.json"
                if (H / filename).exists():
                    d = read(H / filename)
                    if 'error' not in d:
                        done.append(filename)
                        continue
                try:
                    f = ConsistentFrame(r['net'], alpha, p['div'], hydrate(g))
                    force, C, _ = response_basis(f)
                    expected = np.array(p['Cp' if phase == 'soft' else 'Cm'])
                    assert la.norm(C - expected) / la.norm(C) < 1e-10
                    extras = list(p['bloch_vectors'])
                    acdirs = []
                    if phase == 'soft':
                        label = 'compatible_' + path
                        acold = old['details'][label]['acoustic']
                        acdirs.append(acold.get('at_root', acold.get('at_upper', {})).get('direction'))
                        extras.extend((x['k'] for x in old['details'][label]['roots']))
                        if path == 'tensor':
                            extras.extend((c['k'] for c in prev['cutoffs'].values()))
                    else:
                        extras.extend((x['k'] for x in p['two_branch']['matrix_crystal_roots']))
                        acold = p['two_branch']['matrix_acoustic']
                        if acold:
                            acdirs.append(acold.get('at_root', acold.get('at_upper', {})).get('direction'))
                    d = search(f, force, stress, extras, acdirs)
                    if phase == 'soft' and path == 'tensor':
                        assert d['pressure'] <= prev['cutoffs']['0.025']['pressure'] * (1 + 1e-06)
                    d.update(net=r['net'], tag=r['tag'], condition=r['condition'], phase=phase, path=path, alpha=alpha, T=stress, s=s, applied=d['pressure'] / s, source=old['source'])
                    dump(filename, d)
                    done.append(filename)
                except Exception:
                    dump(filename, dict(net=r['net'], tag=r['tag'], phase=phase, path=path, error='Numerical calculation failed; rerun to inspect the exception.'))
                    print('FAILED', filename, 'Numerical calculation failed; rerun to inspect the exception.', flush=True)
                gc.collect()
        dump('l1c_execution.json', dict(status='running', completed=len(done), last=r['tag'], sources=SOURCES))
    dump('l1c_execution.json', dict(status='complete', completed=len(done), expected=4 * len(rows), sources=SOURCES))
if __name__ == '__main__':
    main()
