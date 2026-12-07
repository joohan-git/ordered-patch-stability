import os, sys, time, json, gc, hashlib, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for key in ['S1_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'
os.environ['K08_S1_WORK'] = str(HERE / 'r7_scratch')
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_common as RC
import inc_common as IC
from r5_helpers import eigenpair, tight_variable, IterativeTangent
from r3_common import memory_guard, response_basis, window_calibration, S, batch_geo
from r5_pardiso import PardisoCondensed, set_threads
import computations.inclusions.soft_frame as SF
from vcommon import ball
import numpy as np, scipy.linalg as la, scipy.sparse.linalg as sla
from scipy.optimize import minimize, brentq
read = RC.read
dump = RC.dump
memory = RC.memory
SF.CondensedFactor = PardisoCondensed

def freeze(path, obj):
    path = Path(path)
    if path.exists():
        assert read(path) == json.loads(json.dumps(obj, default=RC.plain)), 'immutable protocol changed'
    else:
        dump(path, obj)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def graph_setup(name, kind):
    if kind == 'web':
        g = RC.graph(name)
        data = RC.hydrate(g)
    else:
        g = IC.ec_graph(name)
        data = IC.hydrate_ec(g)
    SF.graph_data = lambda n: data
    return (g, data)

def crystal(name, kind='web', radius=0.02):
    g, d = graph_setup(name, kind)
    f = RC.ConsistentFrame(name, radius, 2, d)
    a = RC.ConsistentAtlas(f)
    return (f, a, g)
DIR = np.vstack([RC.directions(20000), np.array([n for n in itertools.product([-1, 0, 1], repeat=3) if any(n)], float)])
DIR = DIR / la.norm(DIR, axis=1)[:, None]

def acoustic_min(C, C0):
    A = C.reshape(3, 3, 3, 3)
    A0 = C0.reshape(3, 3, 3, 3)
    Q = np.einsum('ajbl,nj,nl->nab', A, DIR, DIR)
    Q0 = np.einsum('ajbl,nj,nl->nab', A0, DIR, DIR)
    Linv = np.linalg.inv(np.linalg.cholesky(Q0))
    Qn = Linv @ Q @ Linv.transpose(0, 2, 1)
    vals = np.linalg.eigvalsh(Qn)[:, 0]
    ix = np.argsort(vals)[:5]

    def fun(n):
        n = n / la.norm(n)
        P = np.kron(np.eye(3), n[:, None])
        return la.eigvalsh(P.T @ C @ P, P.T @ C0 @ P, check_finite=False)[0]
    best = (float(vals[ix[0]]), DIR[ix[0]])
    for j in ix:
        r = minimize(fun, DIR[j], method='Nelder-Mead', options=dict(maxiter=500, xatol=2e-08, fatol=2e-11))
        if r.fun < best[0]:
            best = (float(r.fun), r.x / la.norm(r.x))
    return dict(value=best[0], direction=best[1], dense_min=float(vals[ix[0]]), directions=len(DIR))

def dense_le(at):
    upper = float(at.gamma * (1 - 1e-05))
    C0 = at.tangent(0.0)
    a = acoustic_min(at.tangent(upper), C0)
    if a['value'] > 0:
        return dict(bound=upper, censored=True, at_upper=a)
    root = brentq(lambda t: acoustic_min(at.tangent(t), C0)['value'], 0, upper, xtol=upper * 1e-11, rtol=1e-11)
    return dict(bound=root, censored=False, at_root=acoustic_min(at.tangent(root), C0), p_LE=root * at.p0)

def ball_solve(fc, R, centre, rule):
    K, H, nj = ball(fc, R, centre, rule)
    fac = PardisoCondensed(K, nj, 6) if 0 < nj < K.shape[0] else None
    inv = sla.LinearOperator(K.shape, matvec=fac.solve if fac else sla.splu(K).solve, dtype=float)
    vals, V = sla.eigsh(H, k=1, M=K, Minv=inv, which='LA', tol=2e-11, maxiter=8000, ncv=28, v0=np.random.default_rng(20261207).normal(size=K.shape[0]))
    t = float(1 / vals[0])
    kv = K @ V[:, 0]
    hv = H @ V[:, 0]
    res = float(la.norm(kv - t * hv) / (la.norm(kv) + abs(t) * la.norm(hv)))
    assert res < 1e-07, res
    return dict(load=t, ndof=K.shape[0], residual=res)

def simple_transfer(f, fc):
    pre = fc.prestress('stress')
    ef = np.array(pre['full_element_forces']) / (-np.trace(pre['stress']) / 3)
    _, masks = IC.element_windows(f, [1.0, 1.5, 2.0, 2.5, 3.0])
    wins = {}
    core = max(0.5 * f.R, f.R - max(f.data['lengths']))
    for r, m in masks.items():
        if not m.any():
            continue
        sig = IC.window_stress(f, m)
        pref, _ = IC.window_reference_pressure(f, m, ef[f.element_type])
        wins[str(r)] = float(-np.trace(sig) / 3 / f.p0 / pref)
    valid = [s for r, s in wins.items() if float(r) <= core]
    return dict(windows=wins, s_core=float(np.mean(valid)) if valid else wins.get('1.0'), core_radius=core)

def solve_inclusion(f, out, predpath):
    pred = read(predpath)
    out['prediction_file'] = Path(predpath).name
    path = HERE / ('r7_inclusion_' + out['tag'] + '.json')
    start = time.perf_counter()
    cpu = time.process_time()
    out.update(complete=False, ndof=f.ndof, R=float(f.R), preload_residual=f.pre['residual'], bloch=[])
    dump(path, out)
    vg, ug, rg = eigenpair(f, count=2)
    f._deflation = (ug[f.free].copy(), vg.copy())
    out['Gamma'] = dict(pressure=vg * f.p0, residual=rg)
    vv, uv, ev, rv = tight_variable(f, count=2, tol=2e-13)
    out['free_cell'] = dict(pressure=vv * f.p0, residual=rv, mode=f.stats(uv[:, 0], ev[:, 0]))
    best = (float(vv[0] * f.p0), 'free_cell', uv[:, 0].copy(), ev[:, 0].copy(), None)
    if vg[0] < vv[0]:
        best = (float(vg[0] * f.p0), 'Gamma', ug[:, 0].copy(), None, None)
    del ug, uv
    gc.collect()
    dump(path, out)
    print('ROOT', out['tag'], out['free_cell']['pressure'], rv, flush=True)
    at = IterativeTangent(f)
    upper = float(vg[0] * (1 - 0.0001))
    C = at.tangent(upper)
    a = acoustic_min(C, at.C0)
    if a['value'] > 0:
        out['acoustic'] = dict(censored=True, p_bound=upper * f.p0, at_upper=a)
    else:
        root = brentq(lambda t: acoustic_min(at.tangent(t), at.C0)['value'], 0, upper, xtol=upper * 1e-09, rtol=1e-09)
        out['acoustic'] = dict(censored=False, pressure=root * f.p0, at_root=acoustic_min(at.tangent(root), at.C0))
        if root * f.p0 < best[0]:
            best = (float(root * f.p0), 'acoustic', None, None, None)
    check = min(best[0] / f.p0 * (1 - 0.0001), upper)
    out['schur_min_below_first'] = float(la.eigvalsh(at.gibbs(check), S.T @ at.C0 @ S)[0])
    out['schur_iterations'] = {str(k): v for k, v in at.iterations.items()}
    del at
    gc.collect()
    dump(path, out)
    print('ACOUSTIC', out['tag'], out['acoustic'], flush=True)
    for k in pred['bloch_vectors']:
        t = time.perf_counter()
        loads, u, res = eigenpair(f, k, 1)
        p = float(loads[0] * f.p0)
        out['bloch'].append(dict(k=k, pressure=p, residual=res[0]))
        if p < best[0]:
            best = (p, 'Bloch', u[:, 0].copy(), None, np.array(k))
        del u
        gc.collect()
        dump(path, out)
        print('BLOCH', out['tag'], len(out['bloch']), p, flush=True)
    pc, kind, u, e, k = best
    mode = dict(location='extended acoustic') if u is None else f.stats(u, e, k)
    out['first'] = dict(pressure=pc, kind=kind, k=k, mode=mode)
    out['first']['numerically_tied_branches'] = [label for label, p in [('Gamma', out['Gamma']['pressure'][0]), ('free_cell', out['free_cell']['pressure'][0]), ('acoustic', out['acoustic'].get('pressure', float('inf')))] if abs(p / pc - 1) <= 1e-08]
    out.update(complete=True)
    if pred.get('p_patch'):
        out['predicted_over_actual'] = pred['p_patch'] / pc
    dump(path, out)
    print('DONE', out['tag'], pc, kind, {k: v for k, v in mode.items() if k != 'tile_energy'}, out['memory'], flush=True)
    return out
