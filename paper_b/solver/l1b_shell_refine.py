import l1b_run as r
import time, json
import numpy as np
import scipy.linalg as la
START = time.process_time()

def shell(C, A, L, side, axes, lo, hi, t):
    f = side ** 3 / (L ** 3 * abs(la.det(A)))
    G = 2 * np.pi * la.inv(L * A).T
    assert G[0, 0] > 0 and max(abs(G[1:, 0])) < 1e-12
    bound = np.ceil(2 * hi / side * L * la.norm(A, axis=1) / (2 * np.pi)).astype(int)
    yz = np.array(list(r.itertools.product(range(-bound[1], bound[1] + 1), range(0, bound[2] + 1))))
    P = np.zeros((6, 6))
    mass = 0.0
    count = 0
    for i in range(bound[0] + 1):
        r.guard(t, 120)
        r.guard(START, 270)
        hh = np.c_[np.full(len(yz), i), yz]
        k = hh @ G
        norm = la.norm(k, axis=1)
        rad = norm * side / 2
        ok = (np.min(k, axis=1) >= -1e-12) & (rad <= hi) & (rad > lo) & (norm > 0)
        k = k[ok]
        norm = norm[ok]
        multiplicity = 2.0 ** np.count_nonzero(abs(k) > 1e-12, axis=1)
        w = multiplicity * f * r.t1_cube.fourier(k, side, axes) ** 2
        P += r.t1_cube.green(C, k / norm[:, None], w)
        mass += w.sum()
        count += int(multiplicity.sum())
    keep = np.eye(6, dtype=bool)
    keep[:3, :3] = True
    P[~keep] = 0.0
    return (P, float(mass), count)

def main():
    pass
    summary = []
    for name in ['ttw', 'fly', 'scn']:
        path = r.HERE / f'l1b_quadrature_{name}.json'
        direct = r.read(path)
        if direct['converged']:
            continue
        r.dump(f'l1b_quadrature_direct_{name}.json', direct)
        t = time.process_time()
        tag = f'C_{name}_L8_d2'
        old = r.read(r.HERE / f'l1a_case_{tag}.json')
        p = r.read(r.ROOT / old['source'])
        g = r.read(r.RT / f't1_graph_{name}.json')
        A = np.array(g['A'])
        Cp = np.array(p['Cp'])
        Cm = np.array(p['Cm'])
        axes = r.t1_cube.axes_for(A)
        G = 2 * np.pi * la.inv(p['L'] * A).T
        out = dict(net=name, original_pass=False, original_last=p['periodic'][-1], refinements=[], converged=False, algorithm='reflection orbits and incremental shells')
        try:
            assert la.norm(axes - np.eye(3)) < 1e-12
            lattice_errors = []
            tensor_errors = []
            for signs in r.itertools.product([-1, 1], repeat=3):
                D = np.diag(signs)
                Q = G @ D @ la.inv(G)
                lattice_errors.append(float(la.norm(Q - np.rint(Q))))
                U = r.S.T @ np.kron(D, D) @ r.S
                tensor_errors.append(float(la.norm(U @ Cm @ U.T - Cm) / la.norm(Cm)))
            assert max(lattice_errors) < 1e-09 and max(tensor_errors) < 1e-10, (lattice_errors, tensor_errors)
            side = r.t1_cube.side_for(p['R'])
            tail = r.t1_cube.green(Cm, axes, np.ones(3) / 3)
            Ps, mass, count = shell(Cm, A, p['L'], side, axes, 0, 24, t)
            Ps += (1 - p['fraction'] - mass) * tail
            Po, _ = r.t1_cube.periodic(Cm, A, p['L'], side, axes, 24)
            errP = float(la.norm(Ps - Po) / la.norm(Po))
            hs = r.t1_cube.transfer(Cp, Cm, Ps, p['fraction'])
            ho = r.t1_cube.transfer(Cp, Cm, Po, p['fraction'])
            errS = float(la.norm(hs['sigma'] - ho['sigma']) / la.norm(ho['sigma']))
            assert max(errP, errS) < 1e-09, (errP, errS)
            out['equivalence_check'] = dict(P_relative_error=errP, stress_relative_error=errS, reciprocal_reflection_errors=lattice_errors, tensor_reflection_errors=tensor_errors)
            last = p['periodic'][-1]
            previous = np.array(last['sigma'])
            mass = last['raw_Parseval_mass']
            count = last['wavevectors']
            lo = last['cutoff_k_halfside']
            raw = np.array(last['P']) - last['face_tail_mass'] * tail
            consecutive = 0
            for hi in [216, 288, 432]:
                inc, dm, n = shell(Cm, A, p['L'], side, axes, lo, hi, t)
                raw += inc
                mass += dm
                count += n
                remainder = 1 - p['fraction'] - mass
                assert remainder >= -1e-10
                PP = raw + max(0, remainder) * tail
                h = r.t1_cube.transfer(Cp, Cm, PP, p['fraction'])
                change = float(la.norm(h['sigma'] - previous) / la.norm(h['sigma']))
                consecutive = consecutive + 1 if change < 0.0001 else 0
                info = dict(cutoff_k_halfside=hi, wavevectors=count, raw_Parseval_mass=mass, face_tail_mass=remainder, **h, relative_change=change, s_change_from_original=h['s'] / p['s_pred'] - 1, T_change_from_original=float(la.norm(h['T'] - np.array(p['T_pred'])) / la.norm(h['T'])))
                out['refinements'].append(info)
                previous = h['sigma']
                lo = hi
                r.dump(path.name, out)
                if consecutive >= 2:
                    out['converged'] = True
                    f = r.ConsistentFrame(name, p['rin'], p['div'], r.hydrate(g))
                    force, _, _ = r.response_basis(f)
                    c = r.clamped(f, force, p, h['T'])
                    c['p_applied'] = c['pressure'] / h['s']
                    c['baseline'] = min(c['p_applied'], p['two_branch']['p_matrix_sampled'])
                    c['reference'] = old['reference']
                    c['error'] = c['baseline'] / old['reference'] - 1
                    out['updated_clamp'] = c
                    break
        except Exception:
            out['stop'] = r.traceback.format_exc()
        out.update()
        r.dump(path.name, out)
        summary.append(dict(net=name, converged=out['converged'], completed=len(out['refinements'])))
        print(summary[-1], flush=True)
    r.dump('l1b_shell_execution.json', dict(rows=summary, sources=r.SOURCES))
    r.STOP.set()
if __name__ == '__main__':
    main()
