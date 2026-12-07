from t2_environment import *
net = sys.argv[1]
pred = read(P / f't2_nl_prediction_{net}.json')
import t2_nonlinear_setup as ns
from t2_mechanics import build

def build_case(name, L, Rf, div=4, uniform=None):
    assert name == net and div == 4 and (uniform is None)
    c = {k: pred[k] for k in ['net', 'tag', 'L', 'Rf', 'rin', 'rout', 'div', 'shape', 'graph', 'condition']}
    f = build(c)
    return (f, dict(ndof=f.ndof))
ns.rf.build = build_case
from t2_zero_state_adapter import install as zero_install
from t2_tangent_eigen_adapter import install as tangent_install
zero_install(ns)
tangent_install(ns)
import t2_nonlinear_paths as paths
paths.run(net, 4, sys.argv[2] if len(sys.argv) > 2 else None)
