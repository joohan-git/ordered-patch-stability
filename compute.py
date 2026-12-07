"""Run a selected production calculation in a new private work directory."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import argparse,importlib,json,runpy,sys
from pathlib import Path
from paper_b.datasets import read
from paper_b.workspace import prepare

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('family',choices=('forecast','reference','l1a','l1b','l1c','l1d','wavepacket','nonlinear'))
    p.add_argument('--net',required=True)
    p.add_argument('--work',type=Path,required=True,help='Must be new or empty; calculations can be large.')
    p.add_argument('--radius',type=float,default=6.,help='Wave-packet envelope radius in mean strut lengths.')
    a=p.parse_args()
    if a.work.exists() and any(a.work.iterdir()):p.error('--work must be new or empty')
    work=prepare(a.work)
    if a.family=='wavepacket':
        os.environ.update(NET=a.net,RS=str(a.radius),TAG='recomputed')
        runpy.run_path(str(work/'a6_scan.py'),run_name='__main__');return
    rows=read('t2_results.json')['rows'];row=next((r for r in rows if r['net']==a.net),None)
    if row is None:p.error('Unknown random-composite net')
    tag=row['tag'];exp='t1' if row['condition'] in 'ABC' else 't2'
    def clear(name):
        path=work/name
        assert path.resolve().parent==work
        if path.exists():path.unlink()
    if a.family in ('forecast','reference'):
        noun='prediction' if a.family=='forecast' else 'reference'
        clear(f'{exp}_{noun}_{tag}.json')
        script=f'{exp}_'+('predict.py' if a.family=='forecast' else 'reference.py')
        sys.argv=[script,tag];runpy.run_path(str(work/script),run_name='__main__')
    elif a.family=='l1a':
        import l1a_run as m
        value=m.one(row);m.dump(f'l1a_case_{tag}.json',value)
    elif a.family=='l1b':
        import l1b_run as m
        clear(f'l1b_case_{tag}.json')
        # Other saved cases are retained, so only this net is recomputed.
        m.random_cases()
    elif a.family=='l1c':
        import l1c_crystals as m
        for phase in ('soft','matrix'):
            for path in ('hydro','tensor'):clear(f'l1c_crystal_{tag}_{phase}_{path}.json')
        sys.argv=['l1c_crystals.py',a.net];m.main()
        import l1c_acoustic_complete as completion
        import numpy as np
        old=m.read(work/f'l1a_case_{tag}.json');pred=m.read(work/old['source'])
        g=m.read(work/f'{exp}_graph_{a.net}.json')
        for phase in ('soft','matrix'):
            for path in ('hydro','tensor'):
                name=f'l1c_crystal_{tag}_{phase}_{path}.json';d=m.read(work/name)
                if 'error' in d:raise RuntimeError(d['error'])
                if d['acoustic']['censored']:
                    f=m.ConsistentFrame(a.net,pred['rin' if phase=='soft' else 'rout'],pred['div'],m.hydrate(g))
                    force,_,_=m.response_basis(f);m.dump(name,completion.extend(f,force,d))
    elif a.family=='l1d':
        import l1d_bridge as m
        r=next((r for r in read('l1d_widths.csv') if r['net']==a.net),None)
        if r is None:p.error('This net is matrix controlled and is outside the bridge test')
        m.dump(f'l1d_case_{tag}.json',m.case(r))
    elif a.family=='nonlinear':
        law=next((r for r in read('t2_results.json')['symmetry_law'] if r['net']==a.net),None)
        if law is None:p.error('This net is outside the 14-case nonlinear sample')
        ns=importlib.import_module(exp+'_nonlinear_setup')
        if a.net=='wki':p.error('No matched nonlinear continuation was completed for wki; its unresolved classification is retained.')
        if exp=='t1':
            for name in ('zero_state_adapter','tangent_eigen_adapter'):
                importlib.import_module(exp+'_'+name).install(ns)
        if a.net=='dmc':
            import t2_bloch_memory_adapter
            t2_bloch_memory_adapter.install(ns)
        pred=read(f'{exp}_nl_prediction_{a.net}.json')
        clear(f"{exp}_nl_{a.net}_L{pred['L']}_d4.json")
        script=exp+'_nonlinear_worker.py';sys.argv=[script,a.net]
        runpy.run_path(str(work/script),run_name='__main__')
    print(json.dumps({'family':a.family,'net':a.net,'completed':True}))
if __name__=='__main__':main()
