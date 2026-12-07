from r2_frame import *

def condense(ke, div):
    ne = len(ke) // div
    n = 6 * (div + 1)
    A = np.zeros((ne, n, n))
    ee = ke.reshape(ne, div, 12, 12)
    for j in range(div):
        A[:, 6 * j:6 * j + 12, 6 * j:6 * j + 12] += ee[:, j]
    joint = np.r_[np.arange(6), np.arange(n - 6, n)]
    inside = np.arange(6, n - 6)
    D = A[:, inside[:, None], inside]
    B = A[:, joint[:, None], inside]
    eig = np.linalg.eigvalsh(D)
    minimum = float(eig[:, 0].min())
    if minimum <= 0:
        raise RuntimeError(f'Internal tangent not positive: {minimum}')
    S = A[:, joint[:, None], joint] - B @ np.linalg.solve(D, B.transpose(0, 2, 1))
    return ((S + S.transpose(0, 2, 1)) * 0.5, minimum)

def assemble(parent, dofs, shift, k, n):
    ph = np.exp(2j * np.pi * (shift @ np.asarray(k)))
    real = np.max(abs(ph.imag)) < 1e-12
    M = parent.copy() if real else parent.astype(complex)
    if real:
        ph = ph.real
    M[:, :6, 6:] *= ph[:, None, None]
    M[:, 6:, :6] *= ph.conj()[:, None, None]
    rows = np.repeat(dofs, 12, axis=1).ravel()
    cols = np.tile(dofs, (1, 12)).ravel()
    A = sp.coo_matrix((M.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    A.eliminate_zeros()
    return A

def run(name, L, div):
    tag = f'{name}_L{L}_d{div}'
    stop, peak = guard(tag + '_bloch')
    t = time.perf_counter()
    source = json.loads((env.HERE / f'r2_{tag}.json').read_text())
    model = Frame(name=name, L=L, div=div, uniform=None)
    f = model.f
    n = 6 * f.n0 * f.ncells
    dofs = np.c_[f.dofs[::div, :6], f.dofs[div - 1::div, 6:]]
    shift = f.shifts[div - 1::div]
    P0, d0 = condense(f.Ke, div)
    parent = []
    for row in source['bracket']:
        state = np.load(env.HERE / row['checkpoint'])
        u = model.element_displacements(state['x'])
        q = np.einsum('eij,ej->ei', model.maps, u)
        en, ef, ke = batch_energy(q, model.length, model.EA, model.EI, model.maps, *model.quad)
        P, dmin = condense(ke, div)
        parent.append((P, dmin))
        del u, q, en, ef, ke
        gc.collect()
    del model, f
    gc.collect()
    ks = [list(k) for k in itertools.product([0.0, 0.5], repeat=3) if any(k)]
    ks += np.random.default_rng(20261202).uniform(0, 0.5, (3, 3)).tolist()
    dest = f'r2_{tag}_bloch.json'
    out = dict(tag=tag, normalization='condensed K0 energy', ndof=n, internal_K0_min_eigenvalue=d0, bracket=[dict(p=r['p'], Gamma_eta=r['eigenvalues'][0], internal_min_eigenvalue=d[1], rows=[]) for r, d in zip(source['bracket'], parent)], failures=[])
    try:
        for k in ks:
            tk = time.perf_counter()
            A0 = assemble(P0, dofs, shift, k, n)
            factor = sla.splu(A0.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
            inv = sla.LinearOperator(A0.shape, matvec=factor.solve, dtype=A0.dtype)
            for h, (P, dm) in enumerate(parent):
                A = assemble(P, dofs, shift, k, n)
                rng = np.random.default_rng(20261202)
                v0 = rng.normal(size=n)
                if np.iscomplexobj(A.data):
                    v0 = v0 + 1j * rng.normal(size=n)
                vals, V = sla.eigsh(A0 - A, k=2, M=A0, Minv=inv, which='LA', tol=3e-10, maxiter=3000, ncv=28, v0=v0)
                vals = 1 - vals
                ix = np.argsort(vals)
                vals = vals[ix]
                V = V[:, ix]
                residual = [float(la.norm(A @ v - e * (A0 @ v)) / la.norm(A0 @ v)) for e, v in zip(vals, V.T)]
                row = dict(k=k, eta=vals, residual=residual)
                out['bracket'][h]['rows'].append(row)
                env.dump(dest, out)
                log('r2_bloch', tag=tag, endpoint=h, **row)
                del A, V
            del factor, inv, A0
            gc.collect()
        out['complete'] = True
    except Exception as exc:
        out['failures'].append(dict(k=k, error=repr(exc)))
        raise
    finally:
        out.update()
        env.dump(dest, out)
        stop.set()
if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
