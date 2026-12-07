import numpy as np
from .datasets import number,valid

def score(rows,method,reference='reference',tolerance=.10):
    errors=[];hits=0
    for row in rows:
        value=number(row.get(method));ref=number(row[reference])
        if not valid(row.get('valid',True)) or value is None or not np.isfinite(value):continue
        error=value/ref-1;errors.append(error);hits+=abs(error)<=tolerance+1e-12
    return {'n':len(rows),'converged':len(errors),'hits':int(hits),
            'median_absolute_error_pct':float(np.median(np.abs(errors))*100) if errors else None,
            'signed_median_error_pct':float(np.median(errors)*100) if errors else None,
            'minimum_error_pct':float(min(errors)*100) if errors else None,
            'maximum_error_pct':float(max(errors)*100) if errors else None}

def by_condition(rows,methods,reference='reference'):
    return {c:{m:score([r for r in rows if c=='all' or r['condition'] in c],m,reference) for m in methods}
            for c in ('all','A','B','C','D','E','F','DEF')}
