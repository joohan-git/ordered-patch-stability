from t1_environment import *
net = sys.argv[1]
pred = read(P / f't1_nl_prediction_{net}.json')
import t1_nonlinear_setup as ns
from t1_mechanics import build as composite_build

def build_case(name, L, Rf, div=4, uniform=None):
    assert name == net and div == 4 and (uniform is None)
    c = {k: pred[k] for k in ['net', 'tag', 'L', 'Rf', 'rin', 'rout', 'div', 'shape', 'graph', 'condition']}
    f = composite_build(c)
    return (f, dict(ndof=f.ndof))
ns.rf.build = build_case
import t1_nonlinear_paths as paths
paths.run(net, 4, sys.argv[2] if len(sys.argv) > 2 else None)
