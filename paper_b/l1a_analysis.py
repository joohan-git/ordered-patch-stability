from .datasets import read
from .statistics import by_condition

def analyze():
    methods=['transfer_tensor_capped','isolated_s_capped','scalar_clamp_capped','patch','baseline','full','null']
    return {'scores':by_condition(read('l1a_rows.csv'),methods),'original_cost_ratios_and_dofs':read('l1a_costs.json')['rows'],'refined_cost_ratios_and_dofs':read('l1c_summary.json')['costs']}
