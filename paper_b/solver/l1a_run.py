import os, sys, json, time, ast, hashlib, traceback, gc, ctypes, threading
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parent
RT = Path(__file__).resolve().parent
WT = Path(__file__).resolve().parent
THREAD_KEYS = ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
for key in THREAD_KEYS:
    os.environ[key] = '1'
sys.dont_write_bytecode = True
for key in ['K08_CACHE', 'K08_OUTPUT', 'K08_S1_WORK', 'NUMBA_CACHE_DIR']:
    os.environ[key] = str(HERE / 'l1a_cache')
(HERE / 'l1a_cache').mkdir(exist_ok=True)
os.environ['R2_MAXDOF'] = '150000'
sys.path[:0] = [str(Path(os.environ['K08_RELEASE'])), str(RT)]

def memory_limit():
    return None
JOB = None
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as sla
from scipy.optimize import minimize, brentq
import gemmi, psutil

def threadpool_info():
    return None
from computations.validation.beam_validation import ConsistentFrame
from computations.atlas.edge_center_atlas import sym_basis
from computations.common.sparse_frames import batch_geo
import t1_domain, t2_domain, t1_cube, t2_shapes
S = sym_basis(3)
BASIS = S.T.reshape(6, 3, 3)
SOURCES = {}

def historical_functions(path, names):
    data = path.read_bytes()
    tree = ast.parse(data.decode('utf-8-sig'))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(selected) == len(names), (path, names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), globals())
historical_functions(WT / 'r3_common.py', ['response_basis'])
historical_functions(WT / 'r2_common.py', ['directions'])
historical_functions(WT / 'r7_common.py', ['acoustic_min'])
historical_functions(WT / 'r9_hill.py', ['sphere_P', 'green_sum', 'transfer'])
historical_functions(WT / 'r12_branch.py', ['schur'])
import itertools
DIR = np.vstack([directions(20000), np.array([n for n in itertools.product([-1, 0, 1], repeat=3) if any(n)], float)])
DIR /= la.norm(DIR, axis=1)[:, None]
PROC = psutil.Process()
PEAK = [0]
STOP = threading.Event()

def monitor():
    return None

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)

def dump(name, obj):
    assert name.startswith('l1a_')
    (HERE / name).write_text(json.dumps(obj, indent=2, default=plain, allow_nan=False), encoding='utf-8')

def set_stress(fc, force, stress):
    ef = np.einsum('b,bel->el', S.T @ np.asarray(stress).ravel(), force)
    fc.Gm = list(batch_geo(np.array([e['b'] - e['a'] for e in fc.elements]), ef))

def compatible(fc, force, stress, vectors):
    set_stress(fc, force, stress)
    roots = [dict(k=k, pressure=float(fc.eigen(k, 1)[0])) for k in [[0.0, 0.0, 0.0], *vectors]]
    fc.affine_matrices()
    K, H = (fc.affineK, fc.affineH)
    C0 = schur(K, 9)
    upper = roots[0]['pressure'] * (1 - 1e-05)

    def ac(p):
        return acoustic_min(schur(K - p * H, 9), C0)
    a = ac(upper)
    acoustic = dict(censored=True, upper=upper, at_upper=a)
    candidates = [r['pressure'] for r in roots]
    if a['value'] <= 0:
        p = brentq(lambda p: ac(p)['value'], 0, upper, xtol=upper * 1e-09, rtol=1e-09)
        acoustic = dict(censored=False, pressure=p, at_root=ac(p))
        candidates.append(p)
    return dict(pressure=min(candidates), roots=roots, acoustic=acoustic, ndof=fc.ndof)

def clamped(fc, force, p, stress):
    set_stress(fc, force, stress)
    if p['condition'] in 'ABC':
        K, H, nj, pos = t1_domain.ball(fc, p['R'], p['centre'], 'nodes', p['shape'], t1_cube.axes_for(fc.A))
    else:
        Hshape = t2_shapes.spheroid_matrix(fc.A, p['R']) if p['shape'] == 'spheroid' else p['R'] * np.eye(3)
        K, H, nj, pos = t2_domain.ball(fc, p['R'], p['centre'], 'nodes', 'sphere', t1_cube.axes_for(fc.A), Hshape)
    assert K.shape[0] == p['ball_nodes']['ndof']
    fac = sla.splu(K.tocsc())
    inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=float)
    val, V = sla.eigsh(H, k=1, M=K, Minv=inv, which='LA', tol=2e-11, maxiter=8000, ncv=28, v0=np.random.default_rng(20261207).normal(size=K.shape[0]))
    load = float(1 / val[0])
    kv = K @ V[:, 0]
    hv = H @ V[:, 0]
    residual = float(la.norm(kv - load * hv) / (la.norm(kv) + abs(load) * la.norm(hv)))
    assert load > 0 and residual < 1e-07, (load, residual)
    return dict(pressure=load, ndof=K.shape[0], residual=residual)

def one(row):
    start = time.perf_counter()
    cpu = time.process_time()
    src = RT / f"{row['experiment']}_prediction_{row['tag']}.json"
    p = read(src)
    graphpath = RT / f"{row['experiment']}_graph_{row['net']}.json"
    g = read(graphpath)
    data = dict(name=g['name'], frac=np.asarray(g['frac']), A=np.asarray(g['A']), cn=np.asarray(g['cn']), edges=[(i, j, np.asarray(sh, int)) for i, j, sh in g['edges']], sg=gemmi.find_spacegroup_by_name(g['space_group']), lengths=g['lengths'])
    fc = ConsistentFrame(row['net'], row['rin'], row['div'], data)
    force, Cp, _ = response_basis(fc)
    assert la.norm(Cp - np.asarray(p['Cp'])) / la.norm(Cp) < 1e-10
    h = p.get('patch_transfer', dict(s=p['s_pred'], T=p['T_pred']))
    s = h['s']
    T = np.asarray(h['T'])
    out = dict(net=row['net'], condition=row['condition'], tag=row['tag'], source=str(src.relative_to(ROOT)), s_periodic=s, original_valid=row['valid'], reference=row['actual_pressure'], details={}, errors={})
    if row['net'] == 'ceo':
        check = clamped(fc, force, p, T)
        check['relative_difference'] = check['pressure'] / p['p_D'] - 1
        assert abs(check['relative_difference']) < 1e-08
        out['tensor_clamp_reproduction'] = check
    for label, fn in [('compatible_hydro', lambda: compatible(fc, force, -np.eye(3), p['bloch_vectors'])), ('compatible_tensor', lambda: compatible(fc, force, T, p['bloch_vectors'])), ('clamped_hydro', lambda: clamped(fc, force, p, -np.eye(3)))]:
        t = time.process_time()
        try:
            out['details'][label] = fn()
        except Exception:
            out['errors'][label] = 'Numerical calculation failed; rerun to inspect the exception.'
    Cp = np.asarray(p['Cp'])
    Cm = np.asarray(p['Cm'])
    f = p['fraction'] / (2 if p['shape'] == 'two_spheres' else 1)
    orders = [16, 32, 64, 128, 256] if p['shape'] == 'cube' else [128, 256, 512, 1024]
    last = None
    checks = []
    for order in orders:
        if p['shape'] == 'cube':
            Ps = t1_cube.isolated(Cm, t1_cube.axes_for(fc.A), order)[0]
        elif p['shape'] == 'spheroid':
            Ps = t2_shapes.isolated(Cm, t2_shapes.spheroid_matrix(fc.A, p['R']), order)
        else:
            Ps = sphere_P(Cm, order)
        hd = transfer(Cp, Cm, Ps, 0.0)
        hm = transfer(Cp, Cm, (1 - f) * Ps, f)
        change = None if last is None else float(la.norm(hd['sigma'] - last) / la.norm(hd['sigma']))
        checks.append(dict(order=order, s_dilute=hd['s'], s_meanfield=hm['s'], relative_change=change))
        last = hd['sigma']
        if order >= (32 if p['shape'] == 'cube' else 256) and change < 0.0001:
            break
    out.update(isolated_quadrature=checks, isolated_converged=change < 0.0001, s_dilute=hd['s'], s_meanfield=hm['s'], p_matrix=p['two_branch']['p_matrix_sampled'], crystal_dof=fc.ndof, patch_dof=p['ball_nodes']['ndof'])
    values = {}
    for label, name in [('compatible_hydro', 'transfer_hydro'), ('compatible_tensor', 'transfer_tensor'), ('clamped_hydro', 'scalar_clamp')]:
        values[name] = out['details'][label]['pressure'] / s if label in out['details'] else None
    values['isolated_s'] = p['p_D'] / hd['s'] if out['isolated_converged'] else None
    values['meanfield_s'] = p['p_D'] / hm['s'] if out['isolated_converged'] else None
    for name, value in list(values.items()):
        values[name + '_capped'] = min(value, out['p_matrix']) if value is not None else None
    values.update(patch=row['patch'], baseline=row['baseline'], full=row['full'])
    out.update(forecasts=values)
    return out

def main():
    start = time.perf_counter()
    cpu = time.process_time()
    rows = read(RT / 't2_results.json')['rows']
    wanted = sys.argv[1:]
    rows = [r for r in rows if not wanted or r['net'] in wanted]
    complete = []
    dump('l1a_execution.json', dict(status='running', process_commit_limit=3800000000, sources=SOURCES))
    for r in rows:
        path = HERE / f"l1a_case_{r['tag']}.json"
        if path.exists():
            out = read(path)
        else:
            try:
                out = one(r)
            except Exception:
                out = dict(net=r['net'], tag=r['tag'], condition=r['condition'], fatal='Numerical calculation failed; rerun to inspect the exception.')
            dump(path.name, out)
        complete.append(out)
        gc.collect()
    dump('l1a_execution.json', dict(status='complete', cases=len(complete), process_commit_limit=3800000000, sources=SOURCES))
    STOP.set()
if __name__ == '__main__':
    main()
