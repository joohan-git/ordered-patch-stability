from collections import Counter
import numpy as np
from scipy.stats import binomtest,beta
from .datasets import read,number,valid
from .statistics import by_condition,score

def analyze():
    rows=read('l1c_forecasts.csv')
    methods=['transfer_tensor_capped','isolated_s_capped','scalar_clamp','scalar_clamp_capped','patch','baseline','full','null']
    good=[r for r in rows if valid(r['valid'])]
    q=np.array([float(r['Q']) for r in rows]);domain=[r for r in rows if not valid(r['matrix_first'])]
    observed=[];estimated=[];shield=[];path=[]
    crystals=read('l1c_crystals.csv')
    for row in rows:
        thin=next(x for x in crystals if x['tag']==row['tag'] and x['phase']=='soft' and x['path']=='hydro')
        tensor=next(x for x in crystals if x['tag']==row['tag'] and x['phase']=='soft' and x['path']=='tensor')
        observed.append(float(row['reference'])/float(thin['pressure']))
        estimated.append(float(row['baseline'])/float(thin['pressure']))
        path.append(float(tensor['pressure'])/float(thin['pressure']));shield.append(1/float(row['s']))
    hit=lambda r,k:valid(r['valid']) and abs(float(r[k])/float(r['reference'])-1)<=.1+1e-12
    gains=[r['net'] for r in rows if hit(r,'baseline') and not hit(r,'scalar_clamp_capped')]
    losses=[r['net'] for r in rows if hit(r,'scalar_clamp_capped') and not hit(r,'baseline')]
    out={'scores':by_condition(rows,methods),'error_windows':{str(t):score(rows,'baseline',tolerance=t) for t in (.05,.10,.20)},
         'Q':{'median':float(np.median(q)),'min':float(min(q)),'max':float(max(q)),
              'domain_controlled_median':float(np.median([float(r['Q']) for r in domain])),
              'domain_controlled_max':max(float(r['Q']) for r in domain)},
         'observed_shift':{'median':float(np.median(observed)),'min':min(observed),'max':max(observed)},
         'estimated_shift_median':float(np.median(estimated)),'shielding_median':float(np.median(shield)),
         'path_ratio':{'median':float(np.median(path)),'min':min(path),'max':max(path)},
         'matrix_controlled':len(rows)-len(domain),'domain_controlled':len(domain),
         'mode_census':dict(Counter(r['mode'] for r in rows)),
         'tensor_pair':{'gains':gains,'losses':losses,'sign_p':float(binomtest(len(gains),len(gains)+len(losses)).pvalue)}}
    saved=read('l1c_summary.json')
    for key in ('quadrature_refined','refined_baseline','mesh','mesh_substitution_hits','costs'):
        out[key]=saved[key]
    hits=out['scores']['all']['baseline']['hits'];n=len(rows)
    out['binomial_95']=[float(beta.ppf(.025,hits,n-hits+1)),float(beta.ppf(.975,hits+1,n-hits))]
    out['signed_error_counts']={'over':sum(float(r['baseline'])>float(r['reference']) for r in good),'under':sum(float(r['baseline'])<float(r['reference']) for r in good)}
    ss=[float(r['s']) for r in domain]
    out['domain_stress_transfer']={'min':min(ss),'median':float(np.median(ss)),'max':max(ss)}
    out['converged_matrix_controlled']=sum(valid(r['matrix_first']) and valid(r['valid']) for r in rows)
    ratios=np.array([float(r['null'])/float(r['reference']) for r in rows])
    candidates=np.r_[.9/ratios,1.1/ratios]
    out['constant_scaling_hit_max']=int(max(np.sum(np.abs(c*ratios-1)<=.1+1e-12) for c in candidates))
    out['constant_scaling_hit_max_scope']='All 70 fixed references; coefficient optimized for the hit count.'
    return out
