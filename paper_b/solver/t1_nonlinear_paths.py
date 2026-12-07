from t1_nonlinear_setup import *
from t1_nonlinear_helpers import c9, acoustic
import scipy.linalg as la
from scipy.optimize import brentq, minimize_scalar
import traceback, gc, re

def run(net, div=4, restart_source=None):
    predpath = HERE / f't1_nl_prediction_{net}.json'
    pred = json.loads(predpath.read_text())
    manifest = json.loads((HERE / 't1_nl_prediction_manifest.json').read_text())
    attempt = (int(re.search('_a(\\d+)\\.json$', restart_source).group(1)) + 1 if re.search('_a(\\d+)\\.json$', restart_source) else 2) if restart_source else None
    L = pred['L']
    tag = f'{net}_L{L}_d{div}' + (f'_a{attempt}' if restart_source else '')
    dest = f't1_nl_{tag}.json'
    assert not (HERE / dest).exists(), 'Existing attempts must be preserved; use a new attempt tag.'
    stop, peak = guard(tag)
    t = time.perf_counter()
    cpu = time.process_time()
    out = dict(net=net, L=L, Rf=pred['Rf'], div=div, rows=[], failures=[], complete=False)
    invariant = pred['classification']['full_fraction'] > 1 - 1e-08
    try:
        m = Frame(name=net, L=L, Rf=pred['Rf'], div=div, uniform=None)
        f = m.f
        m.volume_control = invariant
        prior = json.loads((HERE / pred['classification']['source']).read_text())
        pp, V, lr = m.linear(count=3)
        pc = float(prior['first']['pressure'])
        linbloch = []
        ks = [b['k'] for b in sorted(prior['bloch'], key=lambda b: b['pressure'])[:2]]
        if pred['classification']['first_kind'] == 'Bloch':
            k = json.loads(pred['classification']['k'])
            lv, _, res = f.bloch(np.array(k))
            pc = float(lv[0] * f.p0)
            linbloch.append(dict(k=k, p=pc, residual=res))
        c = np.zeros(m.n)
        if invariant:
            c[-6:] = V[-6:, 0] / la.norm(V[-6:, 0])
            response = m.solve0(np.r_[np.zeros(m.n - 6), -np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) * f.volume])
            if c @ response < 0:
                c *= -1
        else:
            c[-6:] = -np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) / np.sqrt(3)
        do_acoustic = pred['classification']['first_kind'] == 'acoustic' or pred['classification']['acoustic_tie']
        if do_acoustic:
            C0, c0er = c9(m, f.Ke)
        adir = prior.get('acoustic', {}).get('at_root', {}).get('direction')
        n = 6 * f.n0 * f.ncells
        dofs = np.c_[f.dofs[::div, :6], f.dofs[div - 1::div, 6:]]
        shift = f.shifts[div - 1::div]
        P0, d0 = bl.condense(f.Ke, div)
        out.update(ndof=m.n, R=f.R, PD=m.PD, p_linear=pc, linear_free_pressures=pp, linear_residuals=lr, linear_bloch=linbloch, stored_linear=prior['first']['pressure'], linear_relative_mesh_shift=pc / prior['first']['pressure'] - 1, linear_mode=m.mode_stats(V[:, 0]), ks=ks, amplitude_cell_vector=c[-6:])
        out['amplitude_kind'] = 'volume reduction 1-J' if m.volume_control else 'hydrostatic cell strain'
        out['linear_checkpoint'] = f't1_nl_{tag}_linear.npz'
        np.savez_compressed(HERE / out['linear_checkpoint'], modes=V, pressures=pp)
        dump(dest, out)
        del V

        def failure(stage, exc, **kw):
            q = dict(stage=stage, error=repr(exc), **kw)
            out['failures'].append(q)
            dump(dest, out)
            log('t1_nl_failure', net=net, **q)
        point_cache = {}

        def point(ratio, x0, kind='pressure', a=None):
            key = ('p', float(ratio)) if a is None else ('a', float(a))
            if key in point_cache:
                old = point_cache[key]
                xx = np.load(HERE / old['checkpoint'])['x']
                row = dict(old, kind=kind, cached_from=old['checkpoint'])
                if kind == 'critical':
                    out['rows'].append(row)
                    dump(dest, out)
                return (xx, row)
            accepted = {r['checkpoint']: r for r in out['rows'] if r.get('accepted_principal_path', True)}
            field = 'ratio_linear' if a is None else 'amplitude'
            if accepted:
                near = min(accepted.values(), key=lambda r: abs(r[field] - key[1]))
                x0 = np.load(HERE / near['checkpoint'])['x']
                if a is not None:
                    ratio = near['ratio_linear']
                if a is None and kind == 'pressure':
                    safe = sorted([r for r in accepted.values() if r['minimum_eta'] > 0], key=lambda r: r['ratio_linear'])
                    if len(safe) >= 2 and ratio > safe[-1]['ratio_linear']:
                        r1 = safe[-1]
                        previous = [r for r in safe[:-1] if r1['ratio_linear'] - r['ratio_linear'] > 1e-08]
                        if previous:
                            r0 = previous[-1]
                            x1 = np.load(HERE / r1['checkpoint'])['x']
                            xprev = np.load(HERE / r0['checkpoint'])['x']
                            factor = min(20.0, (ratio - r1['ratio_linear']) / (r1['ratio_linear'] - r0['ratio_linear']))
                            x0 = x1 + factor * (x1 - xprev)
                            log('t1_nl_pressure_predictor', net=net, target=ratio, source_ratios=[r0['ratio_linear'], r1['ratio_linear']], factor=factor)
            if a is None:
                xx, K, data, info = m.solve(ratio * pc, x0, tol=2e-09, maxiter=8 if invariant else 30)
                p = ratio * pc
            else:
                xx, ll, K, data, info = rf.amplitude(m, a, x0, ratio * pc / m.PD, c=c, tol=2e-09)
                p = ll * m.PD
                ratio = p / pc
            ev, V, er = m.eigen(K, count=8, tol=2e-09)
            if max(er) > 1e-07:
                raise RuntimeError('Eigen residual exceeds 1e-7')
            ac = None
            if do_acoustic:
                C, ce = c9(m, data['ke'])
                ac = acoustic(C, C0, adir)
                ac['schur_residual'] = ce
            P, dm = bl.condense(data['ke'], div)
            bs = []
            bv = []
            for k in ks:
                A0 = bl.assemble(P0, dofs, shift, k, n)
                A = bl.assemble(P, dofs, shift, k, n)
                spc, vec = sc.spectrum(A, A0, vectors=True)
                bs.append(dict(k=k, **spc))
                bv.append(vec)
                del A, A0
                gc.collect()
            vol, vg, vh, F = rf.volume_terms(xx[-6:], f.basis, f.volume)
            ve = V[-6:, 0]
            en = la.norm(ve)
            cellE = np.einsum('a,aij->ij', ve, f.basis)
            row = dict(p=p, ratio_linear=ratio, amplitude=float(1 - data['volume'] / f.volume if m.volume_control else c @ xx), J=data['volume'] / f.volume, cell_strain=np.einsum('a,aij->ij', xx[-6:], f.basis), max_rotation=float(la.norm(data['u'][:, 3:6], axis=1).max()), eigenvalues=ev, eigen_residuals=er, acoustic=ac, bloch=bs, internal_min=dm, solve=info, kind=kind, mode=m.mode_stats(V[:, 0]), hydrostatic_work=dict(c=float(ve @ vg), cell_trace_overlap=float(abs(np.trace(cellE)) / (np.sqrt(3) * en)) if en else 0.0, current_cofactor_overlap=float(abs(ve @ vg) / (la.norm(vg) * en)) if en else 0.0, cell_mode_norm=float(en)))
            row['hydrostatic_work']['K0_dual_normalized_c'] = float(ve @ vg / np.sqrt(vg @ la.cho_solve(m.cf, vg)))
            ck = f"t1_nl_{tag}_{len(out['rows']):03d}.npz"
            np.savez_compressed(HERE / ck, x=xx, p=p, modes=V, eigenvalues=ev, bloch_modes=np.array(bv))
            row['checkpoint'] = ck
            sectors = {'free_cell': float(ev[0]), **{f'Bloch_{j}': float(b['eta'][0]) for j, b in enumerate(bs)}}
            if ac:
                sectors['acoustic'] = ac['value']
            row['minimum_sector'] = min(sectors, key=sectors.get)
            row['minimum_eta'] = min(sectors.values())
            out['rows'].append(row)
            dump(dest, out)
            log('t1_nl_point', net=net, ratio=ratio, eta=ev, acoustic=ac['value'] if ac else None, bloch=[b['eta'][0] for b in bs], amplitude=row['amplitude'], c=row['hydrostatic_work']['c'], residual=info['residual'])
            if a is None:
                point_cache['p', float(ratio)] = row
            else:
                point_cache['a', float(row['amplitude'])] = row
                point_cache['a', float(a)] = row
            return (xx, row)
        x = np.zeros(m.n)
        last = None
        cross = None
        ratios = sorted(set(pred['protocol']['pressure_ratios'] + ([] if invariant else [0.99, 0.995, 1.002, 1.005, 1.01])))
        if restart_source:
            old = json.loads((HERE / restart_source).read_text())
            safe = max([r for r in old['rows'] if r['minimum_eta'] > 0 and r.get('accepted_principal_path', True)], key=lambda r: r['ratio_linear'])
            out['restart_source'] = restart_source
            out['restart_checkpoint'] = safe['checkpoint']
            out['rows'] = [r for r in old['rows'] if r['ratio_linear'] <= safe['ratio_linear'] and r['minimum_eta'] > 0]
            if m.volume_control:
                out['rows'] = [dict(r, prior_amplitude=r['amplitude'], amplitude=1 - r['J']) for r in out['rows']]
                safe = dict(safe, prior_amplitude=safe['amplitude'], amplitude=1 - safe['J'])
            x = np.load(HERE / safe['checkpoint'])['x']
            last = safe
            aa = last['amplitude']
            r0 = last['ratio_linear']
            ratios = []
            step = max(1e-09, min(abs(aa) * 0.002, 2e-06)) if m.volume_control else max(1e-09, min(abs(aa) * 0.003, 2e-08))
            amp_fail = 0
            resume_pressure = safe['ratio_linear'] > 1.0
            if resume_pressure:
                ratios = [r for r in pred['protocol']['pressure_ratios'] if r > safe['ratio_linear']]
            for j in range(0 if resume_pressure else 100):
                try:
                    xx, row = point(r0, x, kind='amplitude', a=aa + step)
                except Exception as exc:
                    failure('restart_amplitude', exc, amplitude=aa + step)
                    step *= 0.5
                    amp_fail += 1
                    if amp_fail > 10:
                        raise
                    continue
                if row['minimum_eta'] < 0 or row['ratio_linear'] < last['ratio_linear']:
                    cross = (last, row, x.copy(), xx.copy(), 'amplitude')
                    break
                x = xx
                last = row
                r0 = row['ratio_linear']
                aa = row['amplitude']
                step = min(step * 1.2, abs(aa) * 0.01 if m.volume_control else 5e-08)
                if r0 >= 1.01:
                    resume_pressure = True
                    ratios = [r for r in pred['protocol']['pressure_ratios'] if r > r0]
                    break
            if cross is None and r0 < 1.29 and (not resume_pressure):
                raise RuntimeError('Restart amplitude continuation exhausted')
        for ratio in ratios:
            if last is not None and ratio <= last['ratio_linear']:
                continue
            candidate = None
            try:
                xx, row = point(ratio, x)
                candidate = row
                if invariant and last is not None and (row['solve']['iterations'] > 8 or (row['eigenvalues'][0] < 0 and abs(row['hydrostatic_work']['K0_dual_normalized_c']) > 1e-07)):
                    raise RuntimeError('Pressure continuation needs a volume-controlled branch check (slow Newton or pressure-coupled negative Gamma mode).')
            except Exception as exc:
                if candidate is not None:
                    candidate['accepted_principal_path'] = False
                    point_cache.pop(('p', float(ratio)), None)
                failure('pressure', exc, ratio=ratio)
                if last is None:
                    raise
                aa = last['amplitude']
                step = max(abs(aa) * 0.002, 1e-08) if m.volume_control else max(abs(aa) * 0.05, 1e-06)
                r0 = last['ratio_linear']
                amp_fail = 0
                recovered = False
                for j in range(100):
                    try:
                        xx, row = point(r0, x, kind='amplitude', a=aa + step)
                    except Exception as aexc:
                        failure('amplitude', aexc, amplitude=aa + step)
                        step *= 0.5
                        amp_fail += 1
                        if amp_fail > 10:
                            raise
                        continue
                    if row['minimum_eta'] < 0 or row['ratio_linear'] < last['ratio_linear']:
                        cross = (last, row, x.copy(), xx.copy(), 'amplitude')
                        break
                    x = xx
                    last = row
                    r0 = row['ratio_linear']
                    aa = row['amplitude']
                    step = min(step * 1.2, abs(aa) * 0.01) if m.volume_control else step * 1.3
                    if r0 >= max(ratio, 1.01):
                        recovered = True
                        break
                if cross is not None:
                    break
                if recovered:
                    continue
                raise RuntimeError('Amplitude continuation exhausted without a loss or recovery')
            if row['minimum_eta'] < 0 and last is not None:
                control = 'amplitude' if invariant and row['eigenvalues'][0] < 0 and (abs(row['hydrostatic_work']['K0_dual_normalized_c']) > 1e-07) else 'pressure'
                cross = (last, row, x.copy(), xx.copy(), control)
                break
            x = xx
            last = row
        if cross:
            lo, hi, xlo, xhi, control = cross
            out['coarse_bracket'] = [lo, hi]
            out['refinement_control'] = control
            dump(dest, out)
            if control == 'amplitude':
                alo, ahi = (lo['amplitude'], hi['amplitude'])
                if ahi <= alo:
                    raise RuntimeError('Amplitude bracket reversed; inspect branch before refinement')

                def fun(a):
                    return point(lo['ratio_linear'], xlo, 'refine_amplitude', a=a)[1]['minimum_eta']
                rt = brentq(fun, alo, ahi, xtol=1e-14 if m.volume_control else 1e-12, rtol=1e-10 if m.volume_control else 2e-07)
                xc, rc = point(lo['ratio_linear'], xlo, 'critical', a=rt)
                da = max(1e-10, min((ahi - alo) * 0.005, 1e-08)) if m.volume_control else max(1e-08, abs(rt) * 0.002, (ahi - alo) * 0.005)
                bracket = [point(rc['ratio_linear'], xc, 'bracket', a=rt + d)[1] for d in [-da, da]]
            else:

                def fun(r):
                    return point(r, xlo, 'refine')[1]['minimum_eta']
                rt = brentq(fun, lo['ratio_linear'], hi['ratio_linear'], xtol=2e-07, rtol=2e-07)
                xc, rc = point(rt, xlo, 'critical')
                bracket = [point(rt + d, xc, 'bracket')[1] for d in [-0.0002, 0.0002]]
            out.update(critical=rc, bracket=bracket, shift_from_linear=rc['ratio_linear'] - 1, clearance=cl.clearance(m, xc), classification='true tangent loss: classification requires critical symmetry and pressure-slope checks')
            if control == 'amplitude' and rc['minimum_sector'] == 'free_cell':
                amin = bracket[0]['amplitude']
                amax = bracket[1]['amplitude']

                def pressure_at(a):
                    xx, ll, _, _, inf = rf.amplitude(m, a, xc, rc['p'] / m.PD, c=c, tol=2e-09)
                    return -ll * m.PD / pc
                opt = minimize_scalar(pressure_at, bounds=(amin, amax), method='bounded', options={'xatol': max(1e-12, (amax - amin) * 0.0001)})
                out['pressure_maximum'] = dict(amplitude=float(opt.x), ratio_linear=float(-opt.fun), success=bool(opt.success), interval=[amin, amax])
        else:
            out['classification'] = 'smooth crossover over tested interval'
            path = [r for r in out['rows'] if r.get('accepted_principal_path', True)]
            path.sort(key=lambda r: r['amplitude'] if m.volume_control else r['ratio_linear'])
            i = min(range(len(path)), key=lambda i: path[i]['minimum_eta'])
            if 0 < i < len(path) - 1:
                seed = np.load(HERE / path[i]['checkpoint'])['x']
                if m.volume_control:

                    def eta_at(a):
                        return point(path[i]['ratio_linear'], seed, 'minimum_refine', a=a)[1]['minimum_eta']
                    opt = minimize_scalar(eta_at, bounds=(path[i - 1]['amplitude'], path[i + 1]['amplitude']), method='bounded', options={'xatol': 1e-11})
                    out['minimum_optimization'] = dict(volume_reduction=float(opt.x), eta=float(opt.fun), success=bool(opt.success))
                else:

                    def eta_at(r):
                        return point(r, seed, 'minimum_refine')[1]['minimum_eta']
                    opt = minimize_scalar(eta_at, bounds=(path[i - 1]['ratio_linear'], path[i + 1]['ratio_linear']), method='bounded', options={'xatol': 2e-05})
                    out['minimum_optimization'] = dict(ratio=float(opt.x), eta=float(opt.fun), success=bool(opt.success))
            accepted = [r for r in out['rows'] if r.get('accepted_principal_path', True)]
            if min((r['ratio_linear'] for r in accepted)) < 1 < max((r['ratio_linear'] for r in accepted)) and (not any((abs(r['ratio_linear'] - 1) < 1e-12 for r in accepted))):
                near = min(accepted, key=lambda r: abs(r['ratio_linear'] - 1))
                point(1.0, np.load(HERE / near['checkpoint'])['x'], 'at_linear')
            minimum = min([r for r in out['rows'] if r.get('accepted_principal_path', True)], key=lambda r: r['minimum_eta'])
            out['eta_minimum'] = minimum
            if minimum['minimum_eta'] < 0:
                raise RuntimeError('Minimum refinement revealed a missed crossing; preserve states for a dedicated root refinement.')
            out['clearance_at_eta_minimum'] = cl.clearance(m, np.load(HERE / minimum['checkpoint'])['x'])
        out['complete'] = True
        indexpath = HERE / 't1_nl_result_index.json'
        index = json.loads(indexpath.read_text()) if indexpath.exists() else {}
        index[net] = dest
        dump(indexpath.name, index)
    except Exception as exc:
        out['failures'].append(dict(stage='run', error=repr(exc)))
        log('t1_nl_run_failure', net=net, error=repr(exc))
        raise
    finally:
        out.update()
        dump(dest, out)
        stop.set()
if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3] if len(sys.argv) > 3 else None)
