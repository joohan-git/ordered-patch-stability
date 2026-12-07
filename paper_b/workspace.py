from pathlib import Path
import os,shutil,sys,json
from .datasets import ROOT,index

def prepare(work):
    work=Path(work).resolve();work.mkdir(parents=True,exist_ok=True)
    for p in (ROOT/'paper_b/solver').glob('*.py'):
        target=work/p.name
        shutil.copy2(p,target)
    for name,p in index().items():
        target=work/name
        if not target.exists():shutil.copy2(p,target)
    os.environ['K08_RELEASE']=str(ROOT/'v1')
    for key in ('K08_CACHE','K08_OUTPUT','K08_S1_WORK','NUMBA_CACHE_DIR'):
        os.environ[key]=str(work/'cache')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','S1_THREADS'):
        os.environ[key]='1'
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(work),str(ROOT/'v1')]
    return work
