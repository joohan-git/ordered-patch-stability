from t2_environment import *
from t2_mechanics import geometry, sector, build
import t2_group as group
from scipy.optimize import minimize_scalar

def state_projection(x, geo, ops):
    N = len(geo['all_pos'])
    u = np.zeros(6 * N)
    u[3:] = x[:-6]
    E = np.einsum('a,aij->ij', x[-6:], group.basis())
    u, pu, pe = group.project(u, E, ops)
    return float(np.sqrt((la.norm(pu - u) ** 2 + N * la.norm(pe - E) ** 2) / (la.norm(u) ** 2 + N * la.norm(E) ** 2 + 1e-300)))

def run(net):
    pred = read(P / f't2_nl_prediction_{net}.json')
    index = read(P / 't2_nl_result_index.json')
    source = index[net]
    out = read(P / source)
    geo = geometry(read(P / f't2_graph_{net}.json'), pred)
    ops, audit = group.operations(geo, read(P / f't2_graph_{net}.json'))
    rows = [r for r in out['rows'] if r.get('accepted_principal_path', True)]
    invariant = pred['classification']['full_fraction'] > 1 - 1e-08
    result = dict(net=net, source=source, invariant_selection=invariant, group_audit=audit, path_complete=out.get('complete'), success=False, classification='unresolved', checks=[])
    defects = []
    for r in rows:
        z = np.load(P / r['checkpoint'])
        defects.append(state_projection(z['x'], geo, ops))
    result['max_path_symmetry_defect'] = max(defects) if defects else None
    result['max_equilibrium_residual'] = max((r['solve']['residual'] for r in rows))
    result['max_eigen_residual'] = max((max(r['eigen_residuals']) for r in rows))
    critical = out.get('critical')
    if not invariant and out.get('complete') and (critical is None):
        result.update(classification='No crossing in checked sectors; law criterion not met', tested_ratio_range=[min((r['ratio_linear'] for r in rows)), max((r['ratio_linear'] for r in rows))], minimum_eta=min((r['minimum_eta'] for r in rows)))
    if critical:
        z = np.load(P / critical['checkpoint'])
        ev = np.array(critical['eigenvalues'])
        V = z['modes']
        use = abs(ev) < 1e-06
        if critical['minimum_sector'].startswith('Bloch'):
            j = int(critical['minimum_sector'].split('_')[1])
            k = np.array(critical['bloch'][j]['k'])
            commensurate = any((la.norm(k * q - np.rint(k * q)) < 1e-06 for q in range(1, 17)))
            critical_sector = {'sector': 'symmetry-breaking', 'reason': 'nonzero supercell translation character', 'commensurate_denominator_at_most_16': commensurate}
            finite = commensurate
        elif critical['minimum_sector'] == 'acoustic':
            critical_sector = {'sector': 'unresolved', 'reason': 'acoustic-only loss requires a finite-cell kernel'}
            finite = False
        elif use.any():
            U = np.zeros((6 * len(geo['all_pos']), int(use.sum())))
            U[3:] = V[:-6, use]
            E = np.einsum('aj,akl->jkl', V[-6:, use], group.basis())
            critical_sector = sector(U, E, ops, len(geo['all_pos']))
            finite = not bool(use[-1])
            critical_sector['cluster_resolved'] = finite
        else:
            critical_sector = {'sector': 'unresolved', 'reason': 'no near-zero Gamma kernel among stored modes'}
            finite = False
        result['critical_sector'] = critical_sector
        bracket = out.get('bracket', [])
        crossing = len(bracket) == 2 and bracket[0]['minimum_eta'] > 0 and (bracket[1]['minimum_eta'] < 0)
        result.update(critical_ratio=critical['ratio_linear'], shift=critical['ratio_linear'] - 1, within2=abs(critical['ratio_linear'] - 1) <= 0.02, within_historical_2p12=abs(critical['ratio_linear'] - 1) <= 0.0212, strict_sign_crossing=crossing, clearance=out.get('clearance'))
        if not invariant:
            success = bool(out.get('complete') and crossing and finite and (critical_sector['sector'] == 'symmetry-breaking') and result['within2'] and (result['max_path_symmetry_defect'] < 1e-07) and (result['max_equilibrium_residual'] <= 1e-08) and (result['max_eigen_residual'] <= 1e-07))
            result.update(success=success, classification='nearby finite-cell symmetry-breaking crossing' if success else 'qualified crossing or failed law criterion')
    if invariant:
        if min((r['ratio_linear'] for r in rows)) > 0.9 or max((r['ratio_linear'] for r in rows)) < 1.1:
            result['near_linear_failure'] = 'accepted path does not cover 0.90--1.10'
        else:
            import t2_nonlinear_setup as ns
            from t2_tangent_eigen_adapter import install as tangent_install
            tangent_install(ns)
            from t2_nonlinear_helpers import c9, acoustic

            def make(name, L, Rf, div=4, uniform=None):
                f = build(pred)
                return (f, dict(ndof=f.ndof))
            ns.rf.build = make
            m = ns.Frame(name=net, L=pred['L'], Rf=pred['Rf'], div=4, uniform=None)
            f = m.f
            pc = out['p_linear']
            ks = out['ks']
            div = 4
            n = 6 * f.n0 * f.ncells
            dofs = np.c_[f.dofs[::div, :6], f.dofs[div - 1::div, 6:]]
            shift = f.shifts[div - 1::div]
            P0, _ = ns.bl.condense(f.Ke, div)
            acneeded = pred['classification']['first_kind'] == 'acoustic' or pred['classification']['acoustic_tie']
            if acneeded:
                C0, _ = c9(m, f.Ke)
            cache = {}

            def evaluate(ratio):
                key = float(ratio)
                if key in cache:
                    return cache[key]['minimum_eta']
                near = min(rows, key=lambda r: abs(r['ratio_linear'] - ratio))
                x0 = np.load(P / near['checkpoint'])['x']
                x, K, data, info = m.solve(ratio * pc, x0, tol=2e-09, maxiter=30)
                ev, V, er = m.eigen(K, count=8, tol=2e-09)
                values = {'Gamma': float(ev[0])}
                bloch = []
                condensed, dm = ns.bl.condense(data['ke'], div)
                for j, k in enumerate(ks):
                    A0 = ns.bl.assemble(P0, dofs, shift, k, n)
                    A = ns.bl.assemble(condensed, dofs, shift, k, n)
                    spectrum = ns.sc.spectrum(A, A0)
                    values['Bloch_' + str(j)] = float(spectrum['eta'][0])
                    bloch.append(spectrum)
                if acneeded:
                    C9, _ = c9(m, data['ke'])
                    ac = acoustic(C9, C0)
                    values['acoustic'] = ac['value']
                else:
                    ac = None
                row = dict(ratio=float(ratio), minimum_eta=min(values.values()), sectors=values, eigenvalues=ev, eigen_residuals=er, equilibrium=info, symmetry_defect=state_projection(x, geo, ops), bloch=bloch, acoustic=ac)
                cache[key] = row
                dest = P / f't2_nl_near_linear_{net}_{len(cache):03d}.npz'
                np.savez_compressed(dest, x=x, modes=V, eigenvalues=ev, p=ratio * pc)
                row['checkpoint'] = dest.name
                dump(f't2_nl_near_linear_progress_{net}.json', list(cache.values()))
                assert info['residual'] <= 1e-08 and max(er) <= 1e-07 and (row['symmetry_defect'] < 1e-07)
                return row['minimum_eta']
            for r in [0.9, 0.95, 1.0, 1.05, 1.1]:
                evaluate(r)
            opt = minimize_scalar(evaluate, bounds=(0.9, 1.1), method='bounded', options={'xatol': 2e-05})
            evaluate(float(opt.x))
            minimum = min(cache.values(), key=lambda r: r['minimum_eta'])
            result.update(near_linear_minimum=minimum, near_linear_optimization={'success': bool(opt.success), 'ratio': float(opt.x), 'eta': float(opt.fun)}, near_linear_points=list(cache.values()))
            result['near_linear_clearance'] = ns.cl.clearance(m, np.load(P / minimum['checkpoint'])['x'])
            result.update(success=bool(out.get('complete') and opt.success and (minimum['minimum_eta'] > 0) and (result['max_path_symmetry_defect'] < 1e-07) and (result['max_equilibrium_residual'] <= 1e-08) and (result['max_eigen_residual'] <= 1e-07)), classification='smooth passage through original linear onset' if minimum['minimum_eta'] > 0 else 'near-linear tangent loss')
    return result
if __name__ == '__main__':
    net = sys.argv[1]
    stop, peak = guard('nonlinear_diagnostics_' + net)
    start = time.perf_counter()
    cpu = time.process_time()
    try:
        out = run(net)
    except Exception:
        out = {'net': net, 'success': False, 'classification': 'unresolved numerical diagnostic'}
    finally:
        out.update()
        dump(f't2_nonlinear_diagnostics_{net}.json', out)
        stop.set()
        print(net, out['classification'], out['success'], flush=True)
