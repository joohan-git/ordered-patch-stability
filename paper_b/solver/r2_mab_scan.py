from r2_frame import *
from r2_bloch import condense, assemble

def spectrum(A, A0, vectors=False):
    fac = sla.splu(A.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
    if not np.array_equal(fac.perm_r, fac.perm_c):
        raise RuntimeError('Bloch inertia: differing permutations')
    piv = fac.U.diagonal()
    imag = float(np.max(abs(piv.imag))) if np.iscomplexobj(piv) else 0.0
    assert imag < 1e-08 * np.max(abs(piv))
    neg = int(np.count_nonzero(piv.real < 0))
    inv = sla.LinearOperator(A.shape, matvec=fac.solve, dtype=A.dtype)
    rng = np.random.default_rng(20261202)
    v0 = rng.normal(size=A.shape[0])
    if np.iscomplexobj(A.data):
        v0 = v0 + 1j * rng.normal(size=A.shape[0])
    ev, V = sla.eigsh(A, k=min(8, max(2, neg + 1)), M=A0, sigma=0.0, OPinv=inv, which='LM', tol=2e-10, maxiter=1000, v0=v0)
    ix = np.argsort(ev)
    ev = ev[ix]
    V = V[:, ix]
    er = [float(la.norm(A @ v - e * (A0 @ v)) / la.norm(A0 @ v)) for e, v in zip(ev, V.T)]
    result = dict(eta=ev, residual=er, negative_inertia=neg, all_negative_captured=int(np.count_nonzero(ev < 0)) == neg)
    return (result, V[:, 0]) if vectors else result

def run(div):
    t = time.perf_counter()
    tag = f'mab_L8_d{div}'
    stop, peak = guard(tag + '_scan')
    source = json.loads((env.HERE / f'r2_{tag}.json').read_text())
    m = Frame(name='mab', L=8, div=div, uniform=None)
    f = m.f
    n = 6 * f.n0 * f.ncells
    dofs = np.c_[f.dofs[::div, :6], f.dofs[div - 1::div, 6:]]
    shift = f.shifts[div - 1::div]
    P0, d0 = condense(f.Ke, div)
    ks = [list(k) for k in itertools.product([0.0, 0.5], repeat=3) if any(k)]
    ks += np.random.default_rng(20261202).uniform(0, 0.5, (3, 3)).tolist()
    source_rows = [r for r in source['rows'] if r['kind'] == 'path' and r['amplitude'] >= 0.02 and (r['amplitude'] not in [0.025, 0.03, 0.04, 0.07, 0.15])]
    out = dict(tag=tag, rows=[], failures=[], normalization='condensed K0 energy; exact inertia')
    dest = f'r2_{tag}_bloch_scan.json'
    if (env.HERE / dest).exists():
        out = json.loads((env.HERE / dest).read_text())
    try:
        for row in source_rows:
            if any((abs(q['amplitude'] - row['amplitude']) < 1e-12 for q in out['rows'])):
                continue
            state = np.load(env.HERE / row['checkpoint'])
            u = m.element_displacements(state['x'])
            q = np.einsum('eij,ej->ei', m.maps, u)
            en, ef, ke = batch_energy(q, m.length, m.EA, m.EI, m.maps, *m.quad)
            P, dm = condense(ke, div)
            del u, q, en, ef, ke
            r = dict(amplitude=row['amplitude'], p=row['p'], ratio_linear=row['ratio_linear'], Gamma_eta=row['eigenvalues'][0], internal_min=dm, bloch=[])
            for k in ks:
                A0 = assemble(P0, dofs, shift, k, n)
                A = assemble(P, dofs, shift, k, n)
                b = dict(k=k, **spectrum(A, A0))
                r['bloch'].append(b)
                del A, A0
                gc.collect()
            out['rows'].append(r)
            env.dump(dest, out)
            log('r2_mab_bloch_scan', tag=tag, a=r['amplitude'], p=r['p'], minimum=min((b['eta'][0] for b in r['bloch'])), negative_inertias=[b['negative_inertia'] for b in r['bloch']])
            if any((b['negative_inertia'] for b in r['bloch'])):
                out['first_negative_amplitude'] = r['amplitude']
                break
        out['complete'] = True
    except Exception as exc:
        out['failures'].append(dict(error=repr(exc)))
        raise
    finally:
        out.update()
        env.dump(dest, out)
        stop.set()
if __name__ == '__main__':
    run(int(sys.argv[1]))
