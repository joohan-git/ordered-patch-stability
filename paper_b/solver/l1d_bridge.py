import threading
import os, sys, ast, json, csv, hashlib, time, traceback, gc, ctypes, itertools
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
    os.environ[k] = str(H / 'l1d_cache')
(H / 'l1d_cache').mkdir(exist_ok=True)
sys.path.insert(0, str(Path(os.environ['K08_RELEASE'])))
SOURCES = {}

def funcs(path, names, replace=None):
    b = path.read_bytes()
    s = b.decode('utf-8-sig')
    if replace:
        s = s.replace(*replace)
    nodes = [n for n in ast.parse(s).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), globals())
funcs(H / 'l1a_run.py', ['memory_limit'], ('3_800_000_000', '3_000_000_000'))
JOB = None
import numpy as np
import scipy.linalg as la
import gemmi, psutil
from scipy.stats import spearmanr, kruskal
from computations.validation.beam_validation import ConsistentFrame
from computations.atlas.edge_center_atlas import sym_basis
from computations.common.sparse_frames import batch_geo
S = sym_basis(3)
BASIS = S.T.reshape(6, 3, 3)
funcs(WT / 'r3_common.py', ['response_basis'])
funcs(H / 'l1a_run.py', ['set_stress'])
funcs(H / 'l1b_run.py', ['hydrate'])
funcs(WT / 'r12_branch.py', ['schur'])
funcs(P / 'fast_bloch.py', ['install'])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
MAN = {}
PROC = psutil.Process()
START = time.process_time()
WALL = time.perf_counter()
FREE = psutil.virtual_memory().available
assert FREE >= 1000000000, FREE

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

def dump(name, d):
    path = H / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d, indent=2, default=plain, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(path)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def case(r):
    start = time.process_time()
    cd = read(H / f"l1c_crystal_{r['tag']}_soft_tensor.json")
    pred = read(P / cd['source'])
    exp = 't1' if r['condition'] in 'ABC' else 't2'
    g = read(RT / f"{exp}_graph_{r['net']}.json")
    ell = float(np.mean(g['lengths']))
    f = ConsistentFrame(r['net'], cd['alpha'], pred['div'], hydrate(g))
    force, C, _ = response_basis(f)
    assert la.norm(C - np.array(pred['Cp'])) / la.norm(C) < 1e-10
    set_stress(f, force, np.array(cd['T']))
    checks = install(f)
    root = cd['pressure']
    target = 1.1 * root
    mode = cd['winner']
    assert mode == r['mode']
    probes = []
    bad = []
    gamma = cd['sectors']['O']
    cache = {}

    def guard():
        return (threading.Event(), [0])

    def bloch(x):
        guard()
        k = f.A @ np.asarray(x) / (2 * np.pi * ell)
        k -= np.rint(k)
        key = tuple(k)
        if key not in cache:
            p = float(f.eigen(k, 1)[0])
            cache[key] = p
            probes.append(dict(k=k, pressure=p))
            if p / root < 0.997:
                bad.append(dict(k=k, ratio=p / root))
        return cache[key] <= target
    if mode == 'A':
        n = np.array(cd['acoustic']['at_root']['direction'])
        n /= la.norm(n)
        x0 = n
        f.affine_matrices()
        C0 = schur(f.affineK, 9)
        Ct = None if gamma <= target else schur(f.affineK - target * f.affineH, 9)

        def inside(u, t):
            guard()
            if Ct is None:
                return True
            direction = n + t * u
            direction /= la.norm(direction)
            B = np.kron(np.eye(3), direction[:, None])
            v = float(la.eigvalsh(B.T @ Ct @ B, B.T @ C0 @ B, check_finite=False)[0])
            probes.append(dict(direction=direction, t=t, at_band_edge_eigenvalue=v))
            return v <= 0
        origin_ok = True
    else:
        x0 = np.zeros(3) if mode == 'O' else 2 * np.pi * ell * la.solve(f.A, np.array(cd['bloch_k']))
        origin_ok = bloch(x0)
        n = x0 / la.norm(x0) if mode == 'B' else None

        def inside(u, t):
            return bloch(x0 + t * u)
    assert origin_ok, 'Stored minimum is outside its 10% band'
    if mode == 'O':
        rays = np.array([v for v in itertools.product([-1, 0, 1], repeat=3) if any(v)], float)
        rays /= la.norm(rays, axis=1)[:, None]
    else:
        axis = np.eye(3)[np.argmin(np.abs(n))]
        e1 = axis - n * (axis @ n)
        e1 /= la.norm(e1)
        e2 = np.cross(n, e1)
        rays = np.array([np.cos(a) * e1 + np.sin(a) * e2 for a in np.arange(16) * 2 * np.pi / 16])
    exits = []
    for u in rays:
        lo = 0.0
        record = None
        for hi in np.geomspace(0.0001, 4, 25):
            if not inside(u, float(hi)):
                left = lo == 0
                if not left:
                    for _ in range(12):
                        mid = (lo + hi) / 2
                        if inside(u, float(mid)):
                            lo = mid
                        else:
                            hi = mid
                record = dict(ray=u, lower=lo, upper=hi, width=0.0001 if left else (lo + hi) / 2, censor='left' if left else None)
                break
            lo = hi
        if record is None:
            record = dict(ray=u, lower=4.0, upper=None, width=4.0, censor='right')
        exits.append(record)
    best = min(exits, key=lambda x: x['width'])
    R = float(2.72 / la.norm(la.inv(f.A), axis=0).max())
    w = best['width'] / ell
    return dict(net=r['net'], tag=r['tag'], condition=r['condition'], mode=mode, ties=cd['ties'], Q=float(r['Q']), R=R, ell=ell, rho=R / ell, w=w, wR=w * R, censor=best['censor'], minimum=root, band_edge=target, x0=x0, T=cd['T'], dof=f.ndof, ray_boundaries=exits, probes=probes, minimum_consistency_failures=bad, operator_relative_errors=checks)

def summarize(results):
    ok = [d for d in results if 'error' not in d]
    groups = {m: [d for d in ok if d['mode'] == m] for m in 'ABO'}
    stats = {m: dict(n=len(ds), median_Q=float(np.median([d['Q'] for d in ds])), median_wR=float(np.median([d['wR'] for d in ds])), median_well=float(np.median([d['w'] * d['ell'] for d in ds]))) for m, ds in groups.items() if ds}
    for m, ds in groups.items():
        if len(ds) >= 3:
            s = spearmanr([d['Q'] for d in ds], [d['wR'] for d in ds])
            stats[m]['spearman_rho'] = float(s.statistic)
            stats[m]['spearman_p'] = float(s.pvalue)
    s = spearmanr([d['Q'] for d in ok], [d['wR'] for d in ok])
    kw = kruskal(*[[d['Q'] for d in ds] for ds in groups.values()])
    order = all((stats['A']['median_Q'] > stats[m]['median_Q'] and stats['A']['median_wR'] < stats[m]['median_wR'] for m in 'BO'))
    censor = sum((d['censor'] is not None for d in ok))
    bad = sum((bool(d['minimum_consistency_failures']) for d in ok))
    gates = dict(coverage=len(ok) == 64, censor_limit=censor <= 6, consistent_minima=bad == 0, correlation=s.statistic <= -0.5 and s.pvalue < 0.01, class_order=order, class_kruskal=kw.pvalue < 0.05)
    return dict(n=len(ok), expected=64, failed=[d['tag'] for d in results if 'error' in d], censored=censor, minimum_failure_cases=bad, spearman_rho=float(s.statistic), spearman_p=float(s.pvalue), classes=stats, kruskal_H=float(kw.statistic), kruskal_p=float(kw.pvalue), gates=gates, passed=all(gates.values()), helper_hashes=SOURCES)

def main():
    rows = [r for r in csv.DictReader((H / 'l1c_forecasts.csv').open()) if r['matrix_first'] == 'False']
    results = []
    dump('l1d_execution.json', dict(status='running'))
    for r in rows:
        path = H / f"l1d_case_{r['tag']}.json"
        if path.exists():
            d = read(path)
        else:
            try:
                d = case(r)
            except Exception:
                d = dict(tag=r['tag'], net=r['net'], error='Numerical calculation failed; rerun to inspect the exception.')
            dump(path.name, d)
        results.append(d)
        print(r['net'], d.get('mode'), d.get('wR'), d.get('censor'), d.get('error', ''), flush=True)
        gc.collect()
    result = summarize(results)
    dump('l1d_summary.json', result)
    columns = ['net', 'tag', 'condition', 'mode', 'ties', 'Q', 'R', 'ell', 'rho', 'w', 'wR', 'censor', 'dof']
    with (H / 'l1d_widths.csv').open('w', newline='', encoding='utf8') as out:
        w = csv.DictWriter(out, columns, extrasaction='ignore')
        w.writeheader()
        w.writerows((d for d in results if 'error' not in d))
    dump('l1d_execution.json', dict(status='complete', **result))
    print(json.dumps(result, indent=2, default=plain), flush=True)
if __name__ == '__main__':
    main()
