import os, sys, time, json, types, importlib.util, hashlib, threading
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parent
R = Path(__file__).resolve().parent
W = Path(__file__).resolve().parent
for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['K08_S1_WORK'] = str(HERE / 't2_scratch')
os.environ['K08_CACHE'] = str(HERE / 't2_cache')
os.environ['NUMBA_CACHE_DIR'] = str(HERE / 't2_numba_cache')
sys.dont_write_bytecode = True
import numpy as np
import psutil
from t2_io import replace as checkpoint_replace

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)

def dump(path, obj):
    path = HERE / path
    assert path.resolve().is_relative_to(HERE)
    assert path.name.startswith('t2_')
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, default=plain), encoding='utf-8')
    checkpoint_replace(temporary, path)

def log(event, **kw):
    return None
env = types.ModuleType('environment')
sys.modules['environment'] = env
env.HERE = HERE
env.STAGE = Path(__file__).resolve().parent
env.PROJECT = ROOT
env.plain = plain
env.dump = dump
env.log = log
sys.path.insert(0, str(env.STAGE))
sys.path.insert(0, str(Path(os.environ['K08_RELEASE'])))

def reuse(name):
    src = R / (name + '.py')
    dest = HERE / ('t2_' + name + '.py')
    data = src.read_bytes()
    dest.write_bytes(data)
    assert dest.read_bytes() == data
    spec = importlib.util.spec_from_file_location(name, dest)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m
nb = reuse('nonlinear_beam')
nf = reuse('nonlinear_frame')
rf = reuse('r2_frame')
rf.log = log
env.log = log

def graph_data(name):
    pred = json.loads((HERE / f't2_prediction_{name}.json').read_text())
    p = W / pred['classification']['graph']
    g = json.loads(p.read_text())
    d = dict(name=name, frac=np.asarray(g.get('frac', g.get('fractional_nodes'))), A=np.asarray(g['A']), cn=np.asarray(g.get('cn', g.get('CN'))), edges=[(i, j, np.asarray(sh, int)) for i, j, sh in g['edges']], sg=rf.gemmi.find_spacegroup_by_name(g.get('space_group', g.get('setting'))), lengths=g['lengths'])
    return (g, d)
rf.graph_data = graph_data
bl = reuse('r2_bloch')
sc = reuse('r2_mab_scan')
cl = reuse('r2_clearance')

def guard(label, cap=6000000000):
    return (threading.Event(), [0])
rf.guard = guard
import inspect
eigensource = inspect.getsource(rf.Frame.eigen)
eigensource = '\n'.join((line[4:] for line in eigensource.splitlines())).replace('self.dense or self.n > 100000', 'self.dense').replace('super().eigen(K, count, v0, tol)', 'NonlinearFrame.eigen(self,K,count,v0,tol)')
namespace = dict(rf.__dict__)
exec(eigensource, namespace)
rf.Frame.eigen = namespace['eigen']
Frame = rf.Frame
amp_source = inspect.getsource(rf.amplitude).replace('if model.n < 100000:', 'if True:')
amp_source = amp_source.replace('con=c@x-a;err=model.residual(r,lam*model.PD)', "con=c@x-a;err=model.residual(r,lam*model.PD)\n        log('amplitude_newton',target=a,iteration=it,ratio_PD=lam,residual=err,constraint=float(con))")
amp_ns = dict(rf.__dict__)
exec(amp_source, amp_ns)
rf.amplitude = amp_ns['amplitude']
from t2_bordered_amplitude import amplitude as bordered_amplitude
rf.amplitude = bordered_amplitude
original_spectrum = sc.spectrum

def spectrum_lowest(A, A0, vectors=False):
    result, V = original_spectrum(A, A0, vectors=True)
    result['lowest_certified'] = result['all_negative_captured']
    if not result['lowest_certified']:
        factor = rf.sla.splu(A0.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
        inv = rf.sla.LinearOperator(A0.shape, matvec=factor.solve, dtype=A0.dtype)
        rng = np.random.default_rng(20261202)
        v0 = rng.normal(size=A0.shape[0])
        if np.iscomplexobj(A.data):
            v0 = v0 + 1j * rng.normal(size=A0.shape[0])
        lam, U = rf.sla.eigsh(A0 - A, k=3, M=A0, Minv=inv, which='LA', tol=3e-10, maxiter=3000, ncv=28, v0=v0)
        eta = 1 - lam
        ix = np.argsort(eta)
        eta = eta[ix]
        U = U[:, ix]
        er = [float(np.linalg.norm(A @ v - e * (A0 @ v)) / np.linalg.norm(A0 @ v)) for e, v in zip(eta, U.T)]
        if max(er) > 1e-07:
            raise RuntimeError(f'Lowest Bloch eigen residual {er}')
        result.update(eta=eta, residual=er, lowest_certified=True, method='K0-minus-tangent largest generalized eigenpairs', all_negative_captured=int(sum(eta < 0)) == result['negative_inertia'])
        V = U[:, 0]
    return (result, V) if vectors else result
sc.spectrum = spectrum_lowest
from t2_environment import graph_data as _t2_graph_data
rf.graph_data = _t2_graph_data
