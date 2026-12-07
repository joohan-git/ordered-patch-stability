from t1_environment import *
from t1_mechanics import geometry, sector
import t1_group as group
import t1_search as search

def classify(f, c, reference):
    g, _ = graph_data(c['net'])
    geo = geometry(g, c)
    ops, audit = group.operations(geo, g)
    first = reference['first']
    kind = first['kind']
    pc = first['pressure']
    modefile = P / f"t1_actual_mode_{c['tag']}.npz"
    if kind == 'Bloch':
        out = dict(sector='symmetry-breaking', prediction='bifurcation within 2%', reason='nonzero composite translation character', k=first['k'])
    elif kind == 'acoustic':
        z = np.load(P / f"t1_mode_{c['tag']}.npz")
        U = z['u'][:, None]
        E = z['gradient'][None]
        E = (E + E.transpose(0, 2, 1)) / 2
        out = sector(U, E, ops, len(geo['all_pos']))
        out['scope'] = 'long-wave candidate; finite-cell bifurcation requires a coincident finite-cell kernel'
        np.savez_compressed(modefile, u=U, E=E)
    else:
        for count in [8, 16]:
            if kind == 'Gamma':
                loads, U, res, _ = search.eig(f, count=count)
                E = np.zeros((len(loads), 3, 3))
            else:
                loads, U, ee, res = search.variable(f, count=count)
                E = np.einsum('aj,akl->jkl', ee, f.basis)
            loads = loads * f.p0
            use = abs(loads / pc - 1) <= 1e-06
            if not use[-1]:
                break
        if not use.any():
            out = {'sector': 'unresolved', 'reason': 'independent eigenspace load mismatch', 'loads': loads}
        else:
            U = U[:, use]
            E = E[use]
            out = sector(U, E, ops, len(geo['all_pos']))
            if use[-1]:
                out.update(sector='unresolved', reason='critical cluster reaches sixteen-mode cap')
            out.update(loads=loads, eigen_residuals=res)
            np.savez_compressed(modefile, u=U, E=E)
    out.update(group_order=len(ops), group_audit=audit, kind=kind, reference_pressure=pc)
    dump(f"t1_actual_symmetry_{c['tag']}.json", out)
    return out
