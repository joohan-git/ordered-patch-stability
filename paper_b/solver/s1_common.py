import os
import sys
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = os.environ.get('S1_THREADS', '4')
sys.dont_write_bytecode = True
import hashlib
import json
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parent
RELEASE = Path(os.environ['K08_RELEASE'])
WORK = Path(os.environ.get('K08_S1_WORK', str(Path(__file__).resolve().parent / 'cache'))).resolve()
WORK.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('K08_CACHE', str(WORK / 'cache'))
os.environ.pop('RCSR_CGD', None)
sys.path.insert(0, str(RELEASE))
import numpy as np
import scipy.linalg as la
import gemmi
CATALOG = RELEASE / 'computations/atlas/catalog.json'
SYM_CACHE = Path(__file__).resolve().parent
EC_MANIFEST = PROJECT / 'r7_graph_manifest.json'

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=plain, allow_nan=False), encoding='utf-8')
    for attempt in range(60):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.5)
    raise PermissionError(str(path))

def identity(graph):
    return hashlib.sha256(json.dumps(graph, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()

def pcu_graph():
    g = dict(name='pcu', frac=[[0.0, 0.0, 0.0]], cn=[6], edges=[[0, 0, [0, 0, 1]], [0, 0, [0, 1, 0]], [0, 0, [1, 0, 0]]], A=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -0.0, 1.0]], lengths=[1.0, 1.0, 1.0], space_group='P m -3 m', crystal_system='cubic', setting=None, nodes=1, edge_count=3, mean_parent_length=1.0)
    g['graph_sha256'] = identity(g)
    return g

def catalog_graph(name):
    expected = {x['name']: x['graph_sha256'] for x in read(CATALOG)['graphs']}[name]
    if name == 'pcu':
        g = pcu_graph()
        if g['graph_sha256'] != expected:
            g = read(WORK / 'graphs_k12' / 'pcu.json')
    else:
        g = read(SYM_CACHE / f'{name}.json')
    content = {k: v for k, v in g.items() if k != 'graph_sha256'}
    h = identity(content)
    return g

def hydrate_sym(g):
    return dict(name=g['name'], frac=np.asarray(g['frac'], float), cn=np.asarray(g['cn']), edges=[(int(i), int(j), np.asarray(sh, int)) for i, j, sh in g['edges']], A=np.asarray(g['A'], float), sg=gemmi.find_spacegroup_by_name(g['space_group']), lengths=g['lengths'], trials=[dict(loader='load_sym', graph_sha256=g['graph_sha256'])])

def ec_graph(name):
    m = read(EC_MANIFEST)
    g = next((x for x in m['graphs'] if x['name'] == name))
    sgname = g.get('setting') or None
    return g

def hydrate_ec(g):
    sg = gemmi.find_spacegroup_by_name(g['setting'])
    return dict(name=g['name'], net={'name': g['name']}, frac=np.asarray(g['fractional_nodes'], float), cn=np.asarray(g['CN']), edges=[(int(i), int(j), np.asarray(sh, int)) for i, j, sh in g['edges']], A=np.asarray(g['A'], float), sg=sg, lengths=g['lengths'], trials=[dict(loader='r7 manifest LD[load_ec]')])

def memory():
    try:
        import psutil
        m = psutil.Process().memory_info()
        vm = psutil.virtual_memory()
        return dict(system_available_GB=vm.available / 2 ** 30)
    except Exception:
        return {}

def available_GB():
    import psutil
    return psutil.virtual_memory().available / 2 ** 30

def sym_basis(d=3):
    out = []
    for i in range(d):
        a = np.zeros((d, d))
        a[i, i] = 1
        out.append(a.ravel())
    for i in range(d):
        for j in range(i + 1, d):
            a = np.zeros((d, d))
            a[i, j] = a[j, i] = 1 / np.sqrt(2)
            out.append(a.ravel())
    return np.array(out).T

def sphere_transfer(Cp, Cm, nmu=128):
    mu, wt = np.polynomial.legendre.leggauss(nmu)
    phi = np.arange(2 * nmu) * np.pi / nmu
    mm, pp = np.meshgrid(mu, phi, indexing='ij')
    n = np.c_[np.sqrt(1 - mm.ravel() ** 2) * np.cos(pp.ravel()), np.sqrt(1 - mm.ravel() ** 2) * np.sin(pp.ravel()), mm.ravel()]
    weights = np.repeat(wt / (4 * nmu), 2 * nmu)
    E = sym_basis(3).T.reshape(6, 3, 3)
    B = np.einsum('aij,nj->nia', E, n)
    Q = np.einsum('nia,ab,njb->nij', B, Cm, B)
    P = np.einsum('nia,nib,n->ab', B, np.linalg.solve(Q, B), weights)
    A = la.solve(np.eye(6) + P @ (Cp - Cm), np.eye(6))
    T = Cp @ A @ la.inv(Cm)
    sigma = (sym_basis(3) @ (T @ np.array([-1.0, -1.0, -1.0, 0, 0, 0]))).reshape(3, 3)
    s = -np.trace(sigma) / 3
    dev = la.norm(sigma + s * np.eye(3)) / (np.sqrt(3) * s)
    return dict(s=float(s), deviatoric_fraction=float(dev), Sigma=sigma, transfer=T, strain_concentration=A)

def deviatoric(sigma):
    p = -np.trace(sigma) / 3
    return float(la.norm(sigma + p * np.eye(3)) / (np.sqrt(3) * abs(p)))

class Timer:

    def __init__(self):
        self.t = time.perf_counter()

    def __call__(self):
        return time.perf_counter() - self.t
