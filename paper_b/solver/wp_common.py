import os, sys, ast, json, time, itertools, gc
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P = Path(__file__).resolve().parent
CACHE = Path(__file__).resolve().parent / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)
for k in ['K08_CACHE', 'K08_OUTPUT', 'K08_S1_WORK', 'NUMBA_CACHE_DIR']:
    os.environ[k] = str(CACHE)
H = Path(__file__).resolve().parent
WT = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(os.environ['K08_RELEASE']))]
import numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla, gemmi, psutil
from computations.validation.beam_validation import ConsistentFrame, ConsistentAtlas
from computations.atlas.edge_center_atlas import sym_basis
from computations.common.sparse_frames import batch_geo
S = sym_basis(3)
BASIS = S.T.reshape(6, 3, 3)

def funcs(path, names):
    s = path.read_bytes().decode('utf-8-sig')
    nodes = [n for n in ast.parse(s).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert len(nodes) == len(names), (path, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), globals())
funcs(WT / 'r3_common.py', ['response_basis'])
funcs(H / 'l1a_run.py', ['set_stress'])
funcs(H / 'l1b_run.py', ['hydrate'])
funcs(WT / 'r2_compact.py', ['ball'])
os.environ['R2_MAXDOF'] = '10000000'
PROC = psutil.Process()

def rd(p):
    return json.loads(Path(p).read_bytes().decode('utf-8-sig'))

def frame(name='ncj'):
    man = rd(P / 'r7_graph_manifest.json')
    if isinstance(man, dict):
        man = man['graphs']
    g = next((g for g in man if g['name'] == name))
    f = ConsistentFrame(name, 0.02, 2, hydrate(g, True))
    at = ConsistentAtlas(f)
    p_h = at.pd(True)['load'] * at.p0
    force, C, _ = response_basis(f)
    set_stress(f, force, -np.eye(3))
    return (f, p_h)

def ballmats(f, R):
    K, Hh, njd, keys = ball(f, R, True)
    keys = np.array(keys)
    pos = (keys[:, :3] + f.frac[keys[:, 3]]) @ f.A
    return (K.tocsr(), Hh.tocsr(), njd, keys, pos)

def bloch_fill(keys, phi, k):
    ph = np.exp(2j * np.pi * (keys[:, :3] @ np.asarray(k)))
    return (phi.reshape(-1, 6)[keys[:, 3]] * ph[:, None]).ravel()

def rss():
    return PROC.memory_info().rss / 2 ** 30
