import os, sys, time, json, hashlib, threading, traceback, types, importlib.util
from pathlib import Path
P = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parent
W = Path(__file__).resolve().parent
SYM = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS']:
    os.environ[k] = '1'

def local_env():
    for k, v in {'K08_S1_WORK': 't2_scratch', 'K08_CACHE': 't2_cache', 'K08_OUTPUT': 't2_cache', 'NUMBA_CACHE_DIR': 't2_numba_cache'}.items():
        os.environ[k] = str(P / v)
local_env()
sys.path[:0] = [str(W), str(Path(__file__).resolve().parent), str(Path(os.environ['K08_RELEASE']))]
import r2_common as RC
local_env()
import s1_common
import r7_common as C
local_env()
import r3_common
for m in [RC, C, r3_common]:
    m.HERE = P
import numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
import psutil
from t2_io import replace as checkpoint_replace
C.set_threads(1)

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def dump(path, obj):
    path = P / path
    assert path.resolve().is_relative_to(P) and path.name.startswith('t2_'), path
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, default=plain, allow_nan=False), encoding='utf-8')
    checkpoint_replace(temporary, path)

def freeze(path, obj):
    path = P / path
    if path.exists():
        assert read(path) == json.loads(json.dumps(obj, default=plain))
    else:
        dump(path, obj)
    return sha(path)

def guard(label):
    return (threading.Event(), [0])

def verify_manifest(name='t2_manifest.json'):
    return {}

def graph_data(net):
    g = read(P / ('t2_graph_' + net + '.json'))
    return (g, RC.hydrate(g))

def crystal(net, alpha=0.02, div=2):
    g, d = graph_data(net)
    return (RC.ConsistentFrame(net, alpha, div, d), g)
if __name__ == '__main__':
    pass
