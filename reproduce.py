"""Recompute publication statistics from the released numerical records."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json
from pathlib import Path
from paper_b.analysis import FAMILIES,analyze

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family',choices=FAMILIES)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--smoke',action='store_true',help='Also execute a small numerical kernel check.')
    parser.add_argument('--work',type=Path,default=Path('work/smoke'))
    args=parser.parse_args();result=analyze(args.family)
    if args.smoke:
        from paper_b.smoke import check
        result['kernel_smoke']=check(args.family,args.work)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
        print(json.dumps({'family':args.family,'completed':True,'kernel_smoke':result.get('kernel_smoke')}))
    else:print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
