import numpy as np
from scipy.stats import spearmanr,kruskal
from .datasets import read

def analyze():
    rows=read('l1d_widths.csv');q=np.array([float(r['Q']) for r in rows]);x=np.array([float(r['wR']) for r in rows])
    rho,p=spearmanr(q,x)
    classes={m:{'n':sum(r['mode']==m for r in rows),
                'median_Q':float(np.median([float(r['Q']) for r in rows if r['mode']==m])),
                'median_wR':float(np.median([float(r['wR']) for r in rows if r['mode']==m]))} for m in 'ABO'}
    kw=kruskal(*[[float(r['Q']) for r in rows if r['mode']==m] for m in 'ABO'])
    gates={'correlation':bool(rho<=-.5 and p<.01),
           'class_order':all(classes['A']['median_Q']>classes[m]['median_Q'] and classes['A']['median_wR']<classes[m]['median_wR'] for m in 'BO'),
           'class_separation':bool(kw.pvalue<.05)}
    return {'n':len(rows),'spearman_rho':float(rho),'spearman_p':float(p),'classes':classes,
            'kruskal_H':float(kw.statistic),'kruskal_p':float(kw.pvalue),'gates':gates,'passed':all(gates.values())}
