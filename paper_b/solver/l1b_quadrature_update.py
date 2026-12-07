import l1b_run as r
import time, json
import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
r.brentq = brentq
r.load_functions(r.WT / 'r2_common.py', ['directions'])
r.load_functions(r.WT / 'r7_common.py', ['acoustic_min'])
r.load_functions(r.WT / 'r12_branch.py', ['schur'])
r.load_functions(r.HERE / 'l1a_run.py', ['compatible'])
r.DIR = np.vstack([r.directions(20000), r.DIR])
r.DIR /= la.norm(r.DIR, axis=1)[:, None]

def main():
    t = time.process_time()
    out = []
    pass
    for name in ['ttw', 'fly', 'scn']:
        r.guard(t, 30)
        d = r.read(r.HERE / f'l1b_quadrature_{name}.json')
        if not d['converged']:
            out.append(dict(net=name, complete=False, reason='stress update incomplete'))
            continue
        tag = f'C_{name}_L8_d2'
        old = r.read(r.HERE / f'l1a_case_{tag}.json')
        p = r.read(r.ROOT / old['source'])
        g = r.read(r.RT / f't1_graph_{name}.json')
        if 'updated_clamp' in d:
            patch_check = d['updated_clamp']
        else:
            thin = r.ConsistentFrame(name, p['rin'], p['div'], r.hydrate(g))
            force, _, _ = r.response_basis(thin)
            h = d['refinements'][-1]
            patch_check = r.clamped(thin, force, p, np.array(h['T']))
            patch_check['p_applied'] = patch_check['pressure'] / h['s']
        f = r.ConsistentFrame(name, p['rout'], p['div'], r.hydrate(g))
        force, Cm, _ = r.response_basis(f)
        assert la.norm(Cm - np.asarray(p['Cm'])) / la.norm(Cm) < 1e-10
        sigma = (-np.eye(3) - p['fraction'] * np.array(d['refinements'][-1]['sigma'])) / (1 - p['fraction'])
        c = r.compatible(f, force, sigma, p['bloch_vectors'])
        patch = patch_check['p_applied']
        pred = min(patch, c['pressure'])
        out.append(dict(net=name, complete=True, sigma_matrix=sigma, matrix=c, patch_check=patch_check, p_patch=patch, forecast=pred, reference=old['reference'], error_pct=(pred / old['reference'] - 1) * 100, hit=abs(pred / old['reference'] - 1) <= 0.1, original_baseline=p['p_baseline'], forecast_change_pct=(pred / p['p_baseline'] - 1) * 100))
    result = dict(rows=out)
    r.dump('l1b_quadrature_updated_forecasts.json', result)
    print(json.dumps(result, indent=2, default=r.plain))
    r.STOP.set()
if __name__ == '__main__':
    main()
