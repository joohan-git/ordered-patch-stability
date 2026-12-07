import os, sys, json, time, ast, hashlib, traceback, gc, ctypes, threading, csv, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parent
WT = Path(__file__).resolve().parent
LL = WT
RT = Path(__file__).resolve().parent
THREAD_KEYS = ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
for k in THREAD_KEYS:
    os.environ[k] = '1'
sys.dont_write_bytecode = True
for k in ['K08_CACHE', 'K08_OUTPUT', 'K08_S1_WORK', 'NUMBA_CACHE_DIR']:
    os.environ[k] = str(HERE / 'l1b_cache')
(HERE / 'l1b_cache').mkdir(exist_ok=True)
os.environ['R2_MAXDOF'] = '15000'
sys.path[:0] = [str(Path(os.environ['K08_RELEASE'])), str(RT)]
SOURCES = {}

def load_functions(path, names):
    raw = Path(path).read_bytes()
    tree = ast.parse(raw.decode('utf-8-sig'))
    parts = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(parts) == len(names)
    exec(compile(ast.Module(body=parts, type_ignores=[]), str(path), 'exec'), globals())
load_functions(HERE / 'l1a_run.py', ['memory_limit'])
JOB = None
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as sla
from scipy.optimize import minimize
import gemmi, psutil
from computations.validation.beam_validation import ConsistentFrame, ConsistentAtlas
from computations.atlas.edge_center_atlas import sym_basis
from computations.common.sparse_frames import batch_geo
import t1_cube, t1_domain, t2_domain, t2_shapes
S = sym_basis(3)
BASIS = S.T.reshape(6, 3, 3)
load_functions(WT / 'r3_common.py', ['response_basis'])
load_functions(HERE / 'l1a_run.py', ['set_stress', 'clamped'])
load_functions(ROOT / 'fast_bloch.py', ['install'])
PROC = psutil.Process()
PEAK = [0]
STOP = threading.Event()

def monitor():
    return None
START = time.perf_counter()
CPU = time.process_time()

def read(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(raw.decode('utf-8-sig'))

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(str(type(x)))

def dump(name, d):
    assert name.startswith('l1b_')
    (HERE / name).write_text(json.dumps(d, indent=2, default=plain, allow_nan=False), encoding='utf-8')

def guard(t=None, cap=180):
    return (threading.Event(), [0])

def hydrate(g, ec=False):
    return dict(name=g['name'], frac=np.asarray(g['fractional_nodes' if ec else 'frac']), cn=np.asarray(g['CN' if ec else 'cn']), A=np.asarray(g['A']), lengths=g['lengths'], edges=[(i, j, np.asarray(sh, int)) for i, j, sh in g['edges']], sg=gemmi.find_spacegroup_by_name(g['setting' if ec else 'space_group']))

def wrap(k):
    return np.asarray(k) - np.rint(k)

def representative(k):
    k = wrap(k)
    for z in k:
        if abs(z) > 1e-10:
            return k if z > 0 else -k
    return k
DIR = np.asarray([d for d in itertools.product([-1, 0, 1], repeat=3) if any(d)], float)
DIR /= la.norm(DIR, axis=1)[:, None]

def grid(n):
    pts = {tuple(np.round(representative(np.asarray(k) / n), 10)) for k in itertools.product(range(n), repeat=3)}
    return [np.asarray(k) for k in sorted(pts) if la.norm(k) > 1e-09]

def search(fc, scale, extra=(), acoustic=None):
    t = time.process_time()
    cache = {}
    runs = []
    errors = install(fc)

    def value(k):
        guard(t)
        k = wrap(k)
        key = tuple(np.round(representative(k), 11))
        if key not in cache:
            cache[key] = float(fc.eigen(k, 1)[0]) / scale
        return cache[key]
    base = grid(4) + [wrap(k) for k in extra if la.norm(wrap(k)) > 1e-09]
    if acoustic is not None:
        z = fc.A @ np.asarray(acoustic)
        z /= la.norm(z)
        dirs = np.vstack([DIR, z, -z])
    else:
        dirs = DIR
    cuts = {}
    for cut in [0.025, 0.1, 0.2]:
        pts = [k for k in base + list(dirs * cut) if la.norm(k) >= cut * (1 - 1e-09)]
        scored = sorted([(value(k), k) for k in pts], key=lambda z: z[0])
        best = scored[0]

        def obj(k):
            if la.norm(wrap(k)) < cut * (1 - 1e-10):
                return 10000.0 + 10000.0 * (cut - la.norm(wrap(k)))
            return value(k)
        seeds = []
        for val, k in scored:
            if all((la.norm(wrap(k - s)) > 0.12 and la.norm(wrap(k + s)) > 0.12 for s in seeds)):
                seeds.append(k)
            if len(seeds) >= (4 if cut == 0.025 else 2):
                break
        for k in seeds:
            o = minimize(obj, k, method='Nelder-Mead', options=dict(maxfev=240, xatol=2e-06, fatol=1e-07))
            val = obj(o.x)
            runs.append(dict(cutoff=cut, success=bool(o.success), nfev=o.nfev, value=val, k=wrap(o.x)))
            if val < best[0]:
                best = (val, wrap(o.x))
        audit = sorted([(value(k), k) for k in grid(6) if la.norm(k) >= cut], key=lambda z: z[0])
        grid_improvement = max(0.0, 1 - audit[0][0] / best[0])
        if audit[0][0] < best[0] * (1 - 1e-07):
            o = minimize(obj, audit[0][1], method='Nelder-Mead', options=dict(maxfev=300, xatol=2e-06, fatol=1e-07))
            runs.append(dict(cutoff=cut, audit=True, success=bool(o.success), nfev=o.nfev, value=obj(o.x), k=wrap(o.x)))
            if obj(o.x) < best[0]:
                best = (obj(o.x), wrap(o.x))
            if audit[0][0] < best[0]:
                best = audit[0]
        val, k = best
        dist = float(la.norm(k))
        B = 2 * np.pi * la.inv(fc.A)
        cuts[str(cut)] = dict(pressure=val * scale, normalized=val, k=k, q=B @ k, distance=dist, cutoff_limited=dist <= cut * 1.01, grid6_improvement=grid_improvement, local_success_at_best=any((r['cutoff'] == cut and r['success'] and (abs(r['value'] / val - 1) < 1e-05) for r in runs)))
    best = cuts['0.025']
    ks = np.asarray(best['k'])
    Binv = fc.A / (2 * np.pi)

    def hessian(h):
        H = np.empty((3, 3))
        f0 = value(ks)
        for i in range(3):
            ei = np.eye(3)[i] * h
            H[i, i] = (value(ks + Binv @ ei) - 2 * f0 + value(ks - Binv @ ei)) / h ** 2
            for j in range(i):
                ej = np.eye(3)[j] * h
                H[i, j] = H[j, i] = (value(ks + Binv @ (ei + ej)) - value(ks + Binv @ (ei - ej)) - value(ks + Binv @ (-ei + ej)) + value(ks - Binv @ (ei + ej))) / (4 * h * h)
        return H / 2
    m1 = hessian(0.01)
    m2 = hessian(0.02)
    eig = la.eigvalsh(m1)
    change = float(la.norm(m1 - m2) / max(la.norm(m1), 1e-30))
    reasons = []
    if best['cutoff_limited']:
        reasons.append('cutoff boundary')
    if eig[0] < -0.01 * la.norm(m1):
        reasons.append('negative curvature')
    if change > 0.25:
        reasons.append('Hessian step dependence >25%')
    cur = dict(applicable=not reasons, reasons=reasons, M_h001=m1 * scale, M_h002=m2 * scale, eigenvalues=eig * scale, relative_step_change=change, c=float(np.pi ** 2 * np.trace(m1) / 3 * scale), c_min=float(np.pi ** 2 * eig[0] * scale), c_max=float(np.pi ** 2 * eig[-1] * scale))
    return dict(cutoffs=cuts, curvature=cur, gamma=float(fc.eigen([0, 0, 0], 1)[0]), cached_evaluations=len(cache), optimizer_runs=runs, fast_bloch_check_errors=errors, crystal_dof=fc.ndof)

def size_cases():
    d = read(LL / 'll1_crystal_balls.json')
    manifest = read(ROOT / 'r7_graph_manifest.json')
    for name in d['refs']:
        path = HERE / f'l1b_size_{name}.json'
        if path.exists() and 'error' not in read(path):
            continue
        t = time.process_time()
        try:
            f = ConsistentFrame(name, 0.02, 2, hydrate(next((g for g in manifest['graphs'] if g['name'] == name)), True))
            at = ConsistentAtlas(f)
            pd = float(at.pd(True)['load'])
            assert abs(pd / d['refs'][name]['pd_load'] - 1) < 1e-09
            rows = [r for r in d['rows'] if r['name'] == name and 'rho' in r]
            fits = {}
            for cutoff in [0, 3, 4]:
                rr = [r for r in rows if r['R'] >= cutoff]
                R = np.array([r['R'] for r in rr])
                y = np.array([r['rho'] for r in rr])
                X = np.c_[np.ones(len(R)), R ** (-2)]
                ab = la.lstsq(X, y)[0]
                res = X @ ab - y
                fits[str(cutoff)] = dict(a=ab[0], b=ab[1], R=R, max_relative_residual=max(abs(res / y)), rms_relative_residual=float(np.sqrt(np.mean((res / y) ** 2))))
            result = search(f, pd)
            result.update(net=name, pd_load=pd, p0=at.p0, fits=fits, rows=rows, LE=at.le())
            dump(path.name, result)
        except Exception:
            dump(path.name, dict(net=name, error='Numerical calculation failed; rerun to inspect the exception.'))
            print('SIZE FAILED', name, 'Numerical calculation failed; rerun to inspect the exception.', flush=True)
        gc.collect()

def random_cases():
    rows = list(csv.DictReader((HERE / 'l1a_rows.csv').open()))
    for row in rows:
        tag = row['tag']
        path = HERE / f'l1b_case_{tag}.json'
        if path.exists():
            continue
        t = time.process_time()
        try:
            old = read(HERE / f'l1a_case_{tag}.json')
            p = read(ROOT / old['source'])
            exp = 't1' if row['condition'] in 'ABC' else 't2'
            g = read(RT / f"{exp}_graph_{row['net']}.json")
            f = ConsistentFrame(row['net'], p['rin'], p['div'], hydrate(g))
            force, Cp, _ = response_basis(f)
            assert la.norm(Cp - np.asarray(p['Cp'])) / la.norm(Cp) < 1e-10
            h = p.get('patch_transfer', dict(s=p['s_pred'], T=p['T_pred']))
            set_stress(f, force, np.asarray(h['T']))
            ac = old['details']['compatible_tensor']['acoustic']
            acdir = ac.get('at_root', ac.get('at_upper', {})).get('direction')
            result = search(f, old['details']['compatible_tensor']['pressure'], p['bloch_vectors'], acdir)
            small = []
            if acdir is not None:
                n = np.asarray(acdir)
                kn = f.A @ n / (2 * np.pi)
                for eps in [0.02, 0.01, 0.005]:
                    small.append(dict(q=eps, k=eps * kn, pressure=float(f.eigen(eps * kn, 1)[0])))
            result.update(net=row['net'], tag=tag, condition=row['condition'], s=h['s'], T=h['T'], R=p['R'], shape=p['shape'], original_valid=old['original_valid'], reference=old['reference'], p_matrix=old['p_matrix'], compatible_tensor=old['details']['compatible_tensor'], compatible_hydro=old['details']['compatible_hydro'], small_k=small)
            dump(path.name, result)
        except Exception:
            dump(path.name, dict(net=row['net'], tag=tag, error='Numerical calculation failed; rerun to inspect the exception.'))
            print('RANDOM FAILED', tag, 'Numerical calculation failed; rerun to inspect the exception.', flush=True)
        gc.collect()
        guard()

def periodic_bounded(C, A, L, side, axes, cutoff, t):
    f = side ** 3 / (L ** 3 * abs(la.det(A)))
    G = 2 * np.pi * la.inv(L * A).T
    bound = np.ceil(2 * cutoff / side * L * la.norm(A, axis=1) / (2 * np.pi)).astype(int)
    yz = np.array(list(itertools.product(range(-bound[1], bound[1] + 1), range(-bound[2], bound[2] + 1))))
    P = np.zeros((6, 6))
    mass = 0.0
    count = 0
    for i in range(bound[0] + 1):
        guard(t, 120)
        hh = np.c_[np.full(len(yz), i), yz]
        if i == 0:
            hh = hh[(hh[:, 1] > 0) | (hh[:, 1] == 0) & (hh[:, 2] > 0)]
        k = hh @ G
        norm = la.norm(k, axis=1)
        ok = (norm * side / 2 <= cutoff) & (norm > 0)
        k = k[ok]
        norm = norm[ok]
        w = 2 * f * t1_cube.fourier(k, side, axes) ** 2
        P += t1_cube.green(C, k / norm[:, None], w)
        mass += w.sum()
        count += 2 * len(w)
    remainder = 1 - f - mass
    assert remainder >= -1e-10
    P += max(0, remainder) * t1_cube.green(C, np.asarray(axes), np.ones(3) / 3)
    return (P, dict(cutoff_k_halfside=cutoff, wavevectors=count, raw_Parseval_mass=float(mass), face_tail_mass=float(remainder)))

def quadrature_cases():
    for name in ['ttw', 'fly', 'scn']:
        t = time.process_time()
        tag = f'C_{name}_L8_d2'
        path = HERE / f'l1b_quadrature_{name}.json'
        if path.exists():
            continue
        old = read(HERE / f'l1a_case_{tag}.json')
        p = read(ROOT / old['source'])
        g = read(RT / f't1_graph_{name}.json')
        A = np.asarray(g['A'])
        Cp = np.asarray(p['Cp'])
        Cm = np.asarray(p['Cm'])
        axes = t1_cube.axes_for(A)
        last = p['periodic'][-1]
        previous = np.asarray(last['sigma'])
        consecutive = 0
        out = dict(net=name, original_pass=p['quadrature_pass'], original_last=last, refinements=[], converged=False)
        try:
            for fac in [1.5, 2, 3]:
                PP, info = periodic_bounded(Cm, A, p['L'], t1_cube.side_for(p['R']), axes, last['cutoff_k_halfside'] * fac, t)
                h = t1_cube.transfer(Cp, Cm, PP, p['fraction'])
                change = float(la.norm(h['sigma'] - previous) / la.norm(h['sigma']))
                consecutive = consecutive + 1 if change < 0.0001 else 0
                info.update(h)
                info.update(relative_change=change, s_change_from_original=h['s'] / p['s_pred'] - 1, T_change_from_original=float(la.norm(h['T'] - np.asarray(p['T_pred'])) / la.norm(h['T'])))
                out['refinements'].append(info)
                previous = h['sigma']
                dump(path.name, out)
                if consecutive >= 2:
                    out['converged'] = True
                    if p['ball_nodes']['ndof'] <= 15000:
                        guard(t, 120)
                        f = ConsistentFrame(name, p['rin'], p['div'], hydrate(g))
                        force, _, _ = response_basis(f)
                        c = clamped(f, force, p, h['T'])
                        c['p_applied'] = c['pressure'] / h['s']
                        c['baseline'] = min(c['p_applied'], p['two_branch']['p_matrix_sampled'])
                        c['reference'] = old['reference']
                        c['error'] = c['baseline'] / old['reference'] - 1
                        out['updated_clamp'] = c
                    break
        except Exception:
            out['stop'] = 'Numerical calculation failed; rerun to inspect the exception.'
        out.update()
        dump(path.name, out)

def main():
    dump('l1b_execution.json', dict(status='running', commit_limit=3800000000))
    status = 'complete'
    try:
        size_cases()
        random_cases()
        quadrature_cases()
    except Exception:
        status = 'stopped'
        print('Numerical calculation failed; rerun to inspect the exception.', flush=True)
    dump('l1b_execution.json', dict(status=status, commit_limit=3800000000, sources=SOURCES))
    STOP.set()
if __name__ == '__main__':
    main()
