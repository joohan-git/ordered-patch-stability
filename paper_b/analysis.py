from collections import Counter
from .datasets import read,index
from .statistics import by_condition
from . import l1a_analysis,l1b_analysis,l1c_analysis,l1d_analysis

FAMILIES=('random','l1a','l1b','l1c','l1d','wavepacket','nonlinear')
def analyze(family):
    if family in ('l1a','l1b','l1c','l1d'):
        return globals()[family+'_analysis'].analyze()
    if family=='random':
        rows=read('t2_results.json')['rows']
        return {'scores':by_condition(rows,['patch','baseline','full'],'actual_pressure'),
                'reference_cases':len(rows),'original_forecasts':True,
                'selection':read('t2_results.json').get('geometry_replacements')}
    if family=='nonlinear':
        rows=read('t2_results.json')['symmetry_law']
        groups={m:[r for r in rows if r['actual_sector']==m] for m in ('invariant','symmetry-breaking')}
        smooth=read('v32_data.json')['random_nonlinear']
        minima={name:{'eta':r['eta_minimum']['minimum_eta'],'ratio_linear':r['eta_minimum']['ratio_linear'],'source':r['source']} for name,r in smooth.items()}
        return {'n':len(rows),'cases':rows,'smooth_path_minima':minima,'classification_counts':dict(Counter(r['classification'] for r in rows)),
                'by_symmetry':{m:{'n':len(g),'resolved':sum(r['success'] for r in g)} for m,g in groups.items()},
                'resolved':sum(r['success'] for r in rows)}
    if family=='wavepacket':
        scans=[]
        for name in sorted(index()):
            if name.startswith('a6_scan_') and name.endswith('.json'):
                d=read(name);scans.append({'file':name,'net':d['net'],'rows':d['rows']})
        best={}
        for scan in scans:
            for row in scan['rows']:
                value=min(row['ritz'],row.get('ritz_tol10',float('inf')),row.get('pool',{}).get('p',float('inf')))
                key=(scan['net'],row['R'])
                if key not in best or value<best[key]['upper_over_ph']:
                    best[key]={'net':key[0],'rho':key[1],'upper_over_ph':value,'source':scan['file']}
        paper=read('v32_data.json')['wavepacket']
        return {'best_saved_bounds':list(best.values()),'reported_bounds':paper['reported_bounds'],
                'estimated_regimes':paper['estimated_regimes'],'ncj_optical':paper['ncj_optical'],'oof_fixed_k':paper['oof_fixed_k'],
                'bounds':read('a10_pool_check.json'),'operator_checks':read('a11_final_checks.json'),
                'landscape':read('a2_landscape.json'),'scans':scans}
    raise ValueError(family)
