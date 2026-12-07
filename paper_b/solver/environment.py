import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS'):
    os.environ[key] = '1'
os.environ['K08_S1_WORK'] = str(HERE / 'scratch')
os.environ['K08_CACHE'] = str(HERE / 'scratch' / 'cache')
sys.dont_write_bytecode = True
STAGE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(Path(os.environ['K08_RELEASE'])))
import json, time, traceback
import numpy as np

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)

def dump(path, obj):
    (HERE / path).write_text(json.dumps(obj, indent=2, default=plain), encoding='utf-8')

def log(event, **kw):
    return None
