from .datasets import read
from .statistics import by_condition

def analyze():
    rows=read('l1b_forecasts.csv')
    candidates=['short','short_cut01','short_cut02','curvature','curvature_ritz','global_constant']
    methods=[m for m in candidates if m in rows[0]]
    source=read('l1b_summary.json')
    return {'scores':by_condition(rows,methods),
            'size_comparison':{k:source[k] for k in ('size_passes','size_n','size_required','global_alpha','sizes')},
            'corrected_matrix_scores':by_condition(read('l1c_forecasts.csv'),methods)}
