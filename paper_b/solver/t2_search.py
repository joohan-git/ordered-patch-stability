from t2_environment import *
from r7_common import *
HERE = P
import scipy.sparse as sp
from pypardiso import PyPardisoSolver
from r3_common import volume_hessian
from r5_pardiso import PardisoCondensed

def canonical(k):
    k = (np.asarray(k, float) + 0.5) % 1 - 0.5
    a = tuple(np.round(k, 10))
    b = tuple(np.round((-k + 0.5) % 1 - 0.5, 10))
    return np.array(min(a, b))

def key(k):
    return ','.join((f'{x:.10f}' for x in canonical(k)))

def sparse_inertia(A):
    if np.iscomplexobj(A.data):
        A = (A + A.T.conj()) * 0.5
        real = sp.bmat([[A.real, -A.imag], [A.imag, A.real]], format='csr')
        result = sparse_inertia(real)
        assert result['positive'] % 2 == 0 and result['negative'] % 2 == 0, result
        return dict(positive=result['positive'] // 2, negative=result['negative'] // 2, perturbed=result['perturbed'], real_embedding=True)
    A = sp.triu((A + A.T.conj()) * 0.5, format='csr')
    A.sort_indices()
    if np.iscomplexobj(A.data):
        A.setdiag(A.diagonal().real)
        A.sort_indices()
    solver = PyPardisoSolver(mtype=-4 if np.iscomplexobj(A.data) else -2)
    try:
        solver.set_phase(12)
        solver._call_pardiso(A, np.zeros(len(A.indptr) - 1, dtype=A.dtype))
        pos, neg = (int(solver.iparm[21]), int(solver.iparm[22]))
        assert pos + neg == A.shape[0], (pos, neg, A.shape, solver.iparm.tolist())
        return dict(positive=pos, negative=neg, perturbed=int(solver.iparm[13]))
    finally:
        solver.free_memory(everything=True)

def sparse_positive(A):
    A = sp.triu((A + A.T.conj()) * 0.5, format='csr')
    A.sort_indices()
    if np.iscomplexobj(A.data):
        A.setdiag(A.diagonal().real)
        A.sort_indices()
    solver = PyPardisoSolver(mtype=4 if np.iscomplexobj(A.data) else 2)
    try:
        solver.set_phase(12)
        solver._call_pardiso(A, np.zeros(A.shape[0], dtype=A.dtype))
        perturbed = int(solver.iparm[13])
        return dict(positive=A.shape[0], negative=0, perturbed=perturbed, method='unperturbed SPD factor') if perturbed == 0 else None
    except Exception:
        return None
    finally:
        solver.free_memory(everything=True)

def inertia(K, H, t, njoint, block):
    A = (K - t * H).tocsc()
    D = A[njoint:, njoint:].tocoo()
    B = A[:njoint, njoint:].tocsr()
    assert np.all(D.row // block == D.col // block)
    nb = (len(A.indptr) - 1 - njoint) // block
    blocks = np.zeros((nb, block, block), dtype=A.dtype)
    blocks[D.row // block, D.row % block, D.col % block] = D.data
    vals = np.linalg.eigvalsh(blocks)
    dn = int(np.sum(vals < 0))
    dp = int(np.sum(vals > 0))
    assert dn + dp == nb * block
    inv = np.linalg.inv(blocks)
    rows = (np.arange(nb)[:, None, None] * block + np.arange(block)[None, :, None] + np.zeros((1, 1, block), int)).ravel()
    cols = (np.arange(nb)[:, None, None] * block + np.arange(block)[None, None, :] + np.zeros((1, block, 1), int)).ravel()
    Di = sp.coo_matrix((inv.ravel(), (rows, cols)), shape=(nb * block, nb * block)).tocsr()
    Di.eliminate_zeros()
    C = (A[:njoint, :njoint] - B @ Di @ B.T.conj()).tocsr()
    C.eliminate_zeros()
    scale = 1 / np.sqrt(K.diagonal()[:njoint].real)
    Q = sp.diags(scale)
    C = Q @ C @ Q
    out = sparse_positive(C) if dn == 0 else None
    if out is None:
        out = sparse_inertia(C)
        out['method'] = 'real symmetric inertia fallback'
    assert out['perturbed'] == 0, ('perturbed pivots cannot certify inertia', out)
    out.update(internal_negative=dn, internal_positive=dp)
    out['negative'] += dn
    out['positive'] += dp
    return out

def eig(f, k=None, count=1, seed=2026121301, gradient=False):
    gamma = k is None or la.norm(k) < 1e-12
    if not gamma and count == 1:
        count = max(count, getattr(f, 't2_optical_cluster', 1))
    K = f.Kf if gamma else f.assemble(f.Ke, k).tocsc()
    H = f.Hf if gamma else f.assemble(f.He, k).tocsc()
    if not gamma and np.max(np.abs(2 * np.array(k) - np.rint(2 * np.array(k)))) < 1e-12:
        K = K.real.tocsc()
        H = H.real.tocsc()
    fac = f.factor if gamma else PardisoCondensed(K, 6 * f.n0 * f.ncells, 6 * (f.div - 1))
    attempts = []
    for attempt, (tol, ncv, corrections) in enumerate([(2e-11, 32, 0), (2e-13, 48, 2), (5e-15, 64, 3)]):

        def inverse(b):
            z = fac.solve(b)
            for _ in range(corrections):
                r = b - K @ z
                if la.norm(r) <= 1e-12 * max(la.norm(b), 1e-30):
                    break
                z += fac.solve(r)
            return z
        inv = sla.LinearOperator(K.shape, matvec=inverse, dtype=K.dtype)
        v0 = np.random.default_rng(seed + attempt * 100).normal(size=K.shape[0])
        val, V = sla.eigsh(H, k=count, M=K, Minv=inv, which='LA', tol=tol, ncv=max(ncv, 2 * count + 12), maxiter=16000, v0=v0)
        ix = np.argsort(val)[::-1]
        t = 1 / val[ix]
        V = V[:, ix]
        res = []
        for j in range(count):
            kv = K @ V[:, j]
            hv = H @ V[:, j]
            res.append(float(la.norm(kv - t[j] * hv) / (la.norm(kv) + abs(t[j]) * la.norm(hv))))
        attempts.append(dict(attempt=attempt, k=k, seed=seed + attempt * 100, tolerance=tol, ncv=ncv, inverse_corrections=corrections, pressure=t * f.p0, residual=res, accepted=max(res) < 1e-07))
        if attempt or max(res) >= 1e-07:
            repairpath = HERE / f"t2_eigen_repairs_{getattr(f, 't2_tag', 'unknown')}.json"
            history = read(repairpath) if repairpath.exists() else []
            history.append(attempts[-1])
            dump(repairpath, history)
        if max(res) < 1e-07:
            break
    assert max(res) < 1e-07, res
    if gamma:
        u = np.zeros((f.ndof, count))
        u[f.free] = V
    else:
        u = V
    grad = None
    if gradient and (not gamma):
        ue = u[:, 0][f.dofs].astype(complex)
        ue[:, 6:] *= np.exp(2j * np.pi * (f.shifts @ np.asarray(k)))[:, None]
        work = np.einsum('ei,eij,ej->e', ue[:, :6].conj(), (f.Ke - t[0] * f.He)[:, :6, 6:], ue[:, 6:])
        denom = float(np.real(np.vdot(V[:, 0], H @ V[:, 0])))
        grad = -4 * np.pi * np.einsum('e,ej->j', work.imag, f.shifts) / denom * f.p0
    return (t, u, res, grad)

def variable(f, count=4, seed=2026121301):
    BH = f.cross(f.He)
    MH = np.einsum('aei,eij,bej->ab', f.affine, f.He, f.affine) - f.p0 * f.volume * (f.S.T @ volume_hessian(3) @ f.S)
    N = len(f.free) + 6

    def action(A, B, M, x):
        return np.r_[A @ x[:-6] + B @ x[-6:], B.T @ x[:-6] + M @ x[-6:]]
    K = sla.LinearOperator((N, N), matvec=lambda x: action(f.Kf, f.BK, f.MK, x), dtype=float)
    H = sla.LinearOperator((N, N), matvec=lambda x: action(f.Hf, BH, MH, x), dtype=float)
    cf = la.cho_factor(f.Ctotal)

    def inverse(b):
        y = f.factor.solve(b[:-6])
        eps = la.cho_solve(cf, b[-6:] - f.BK.T @ y)
        return np.r_[y - f.Z @ eps, eps]
    inv = sla.LinearOperator((N, N), matvec=inverse, dtype=float)
    ev, V = sla.eigsh(H, k=count, M=K, Minv=inv, which='LA', tol=2e-13, ncv=36, maxiter=16000, v0=np.random.default_rng(seed).normal(size=N))
    ix = np.argsort(ev)[::-1]
    t = 1 / ev[ix]
    V = V[:, ix]
    res = []
    for j in range(count):
        kv = K @ V[:, j]
        hv = H @ V[:, j]
        res.append(float(la.norm(kv - t[j] * hv) / (la.norm(kv) + abs(t[j]) * la.norm(hv))))
    assert max(res) < 1e-07, res
    u = np.zeros((f.ndof, count))
    u[f.free] = V[:-6]
    return (t, u, V[-6:], res)
ADIR = np.vstack([RC.directions(80000), np.array([n for n in itertools.product([-1, 0, 1], repeat=3) if any(n)], float)])
ADIR /= la.norm(ADIR, axis=1)[:, None]

def acoustic(C, C0):
    Q = np.einsum('ajbl,nj,nl->nab', C.reshape(3, 3, 3, 3), ADIR, ADIR)
    Q0 = np.einsum('ajbl,nj,nl->nab', C0.reshape(3, 3, 3, 3), ADIR, ADIR)
    Linv = np.linalg.inv(np.linalg.cholesky(Q0))
    vals = np.linalg.eigvalsh(Linv @ Q @ Linv.transpose(0, 2, 1))[:, 0]
    starts = []
    for j in np.argsort(vals):
        if all((abs(ADIR[j] @ ADIR[i]) < 0.98 for i in starts)):
            starts.append(int(j))
        if len(starts) == 12:
            break

    def fun(n):
        n = n / la.norm(n)
        P = np.kron(np.eye(3), n[:, None])
        return la.eigvalsh(P.T @ C @ P, P.T @ C0 @ P, check_finite=False)[0]
    best = (float(vals.min()), ADIR[np.argmin(vals)])
    runs = []
    for j in starts:
        r = minimize(fun, ADIR[j], method='Nelder-Mead', options=dict(maxiter=600, xatol=2e-08, fatol=2e-11))
        n = r.x / la.norm(r.x)
        runs.append(dict(value=float(r.fun), direction=n, success=bool(r.success)))
        if r.fun < best[0]:
            best = (float(r.fun), n)
    return dict(value=best[0], direction=best[1], dense_min=float(vals.min()), directions=len(ADIR), local_starts=runs)

def save_mode(path, u, e, k):
    np.savez_compressed(path, u=u, eps=np.array([]) if e is None else e, k=np.array([]) if k is None else k)

def location(f, u, e=None, k=None):
    stats = f.stats(u, e, k)
    cls = 'core' if stats['core_energy_fraction'] >= 0.5 else 'shell' if stats['patch_energy_fraction'] >= 0.5 else 'extended'
    return (cls, stats)

def validate_inertia(f):
    out = []
    for complex_ in [False, True]:
        for vals in [[1.0, 2.0], [-1.0, 2.0], [-2.0, -1.0]]:
            A = np.diag(vals).astype(complex if complex_ else float)
            if complex_:
                U = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
                A = U @ A @ U.conj().T
            a = sparse_inertia(sp.csc_matrix(A))
            assert a['negative'] == sum((v < 0 for v in vals))
            out.append(a)
    for k in [None, [0.25, 0.125, -0.375]]:
        t, u, res, _ = eig(f, k)
        K = f.Kf if k is None else f.assemble(f.Ke, k).tocsc()
        H = f.Hf if k is None else f.assemble(f.He, k).tocsc()
        for fac in [0.99, 1.01]:
            a = inertia(K, H, fac * t[0], 6 * f.n0 * f.ncells - (3 if k is None else 0), 6 * (f.div - 1))
            assert (a['negative'] == 0) == (fac < 1), (k, fac, a)
            out.append(dict(k=k, factor=fac, pressure=t[0] * f.p0, residual=res, **a))
    return out

def search(f, c, pred, old=None):
    tag = c['tag']
    dest = HERE / f't2_reference_{tag}.json'
    modefile = HERE / f't2_mode_{tag}.npz'
    f.t2_tag = tag
    start = time.perf_counter()
    cpu = time.process_time()
    base = old['first']['pressure'] if old else pred['p_pred']
    out = dict(**c, complete=False, ndof=f.ndof, preload_residual=f.pre['residual'], reference_only=True, checks=[], grid=[], local=[], points=[], baseline_pressure=base)
    if dest.exists():
        prev = read(dest)
        if prev.get('complete'):
            return prev
        out['previous_attempt_file'] = dest.name + '.previous.json'
        dump(HERE / out['previous_attempt_file'], prev)

    def write():
        dump(dest, out)
    best = [float('inf'), None, None, None, None]
    pointcache = {}

    def update(p, kind, u=None, e=None, k=None):
        if p < best[0]:
            best[:] = [float(p), kind, None, None, None if k is None else np.array(k)]
            if u is not None:
                cl, stats = location(f, u, e, k)
                best[2] = cl
                best[3] = stats
                save_mode(modefile, u, e, k)
            else:
                best[2] = 'extended'
                best[3] = {'location': 'acoustic limit'}
            out['best'] = dict(pressure=best[0], kind=kind, k=k, mode_class=best[2], mode=best[3])
            write()
    for seed in [2026121301, 2026121302]:
        t, u, res, _ = eig(f, count=4, seed=seed)
        out['checks'].append(dict(kind='Gamma', seed=seed, pressure=t * f.p0, residual=res))
        if seed == 2026121301:
            f._deflation = (u[f.free, :].copy(), t.copy())
            gamma = float(t[0])
        update(t[0] * f.p0, 'Gamma', u[:, 0])
        del u
        t, u, e, res = variable(f, 4, seed)
        out['checks'].append(dict(kind='free_cell', seed=seed, pressure=t * f.p0, residual=res))
        update(t[0] * f.p0, 'free_cell', u[:, 0], e[:, 0])
        del u, e
        write()
    at = IterativeTangent(f)
    upper = gamma * (1 - 0.0001)
    aa = acoustic(at.tangent(upper), at.C0)
    if aa['value'] > 0:
        ac = dict(censored=True, p_bound=upper * f.p0, at_upper=aa)
    else:
        root = brentq(lambda t: acoustic(at.tangent(t), at.C0)['value'], 0, upper, xtol=upper * 1e-09, rtol=1e-09)
        ac = dict(censored=False, pressure=root * f.p0, at_root=acoustic(at.tangent(root), at.C0))
        update(root * f.p0, 'acoustic')
    out['acoustic'] = ac
    write()
    roots = f._deflation[1]
    cluster = int(np.sum(roots <= roots[0] * (1 + 0.0001)))
    f.t2_optical_cluster = 8 if cluster >= 2 and best[0] >= 0.98 * gamma * f.p0 else 1
    out['optical_cluster_solver_modes'] = f.t2_optical_cluster
    if old:
        for b in old['bloch']:
            kk = canonical(b['k'])
            pointcache[key(kk)] = dict(k=kk, pressure=b['pressure'], source='r12', residual=b['residual'])
            if b['pressure'] < best[0]:
                t, u, res, _ = eig(f, kk)
                update(t[0] * f.p0, 'Bloch', u[:, 0], k=kk)
                del u

    def point(k, count=1, seed=2026121301, grad=False, source='local'):
        k = (np.asarray(k) + 0.5) % 1 - 0.5
        if la.norm(k) < 0.002 and source != 'small-q':
            if la.norm(k) < 1e-10:
                return (min(gamma * f.p0, ac.get('pressure', float('inf'))), np.zeros(3))
            n = k @ la.inv(f.L * f.A).T
            n /= la.norm(n)
            P = np.kron(np.eye(3), n[:, None])

            def fun(t):
                return la.eigvalsh(P.T @ at.tangent(t) @ P, P.T @ at.C0 @ P)[0]
            pa = gamma * f.p0 if fun(upper) > 0 else brentq(fun, 0, upper, xtol=upper * 1e-09) * f.p0
            out.setdefault('near_Gamma_directions', []).append(dict(k=k, direction=n, pressure=pa))
            if pa < best[0]:
                ac.update(censored=False, pressure=pa, at_root=dict(value=float(fun(pa / f.p0)), direction=n, source='local directional acoustic improvement'))
                out['acoustic'] = ac
                update(pa, 'acoustic')
            write()
            return (pa, np.zeros(3))
        out['active_point'] = dict(k=k, count=count, seed=seed, source=source)
        write()
        t, u, res, g = eig(f, k, count, seed, grad)
        p = float(t[0] * f.p0)
        row = dict(k=k, pressure=p, residual=max(res), source=source, seed=seed, branches=t * f.p0)
        pointcache[key(k)] = row
        out['points'].append(row)
        out['active_point'] = None
        update(p, 'Bloch', u[:, 0], k=k)
        del u
        write()
        return (p, g)
    if not (HERE / 't2_spd_composite_validation.json').exists():
        try:
            vv = validate_inertia(f)
            dump(HERE / 't2_spd_composite_validation.json', dict(pass_check=True, net=c['net'], checks=vv))
        except Exception:
            import traceback
            dump(HERE / f't2_spd_validation_failure_{int(time.time())}.json', dict(pass_check=False))
            raise
    if not (HERE / 't2_gradient_validation.json').exists():
        k = np.array([0.231, 0.173, -0.319])
        p, g = point(k, grad=True, source='gradient-check')
        fd = []
        for j in range(3):
            dk = np.eye(3)[j] * 2e-05
            pa, _ = point(k + dk, source='gradient-check')
            pb, _ = point(k - dk, source='gradient-check')
            fd.append((pa - pb) / 4e-05)
        err = float(la.norm(g - np.array(fd)) / base)
        dump(HERE / 't2_gradient_validation.json', dict(net=c['net'], analytic=g, finite_difference=fd, normalized_error=err, pass_check=err < 0.002))
        assert err < 0.002, err

    def local(starts, stage):
        for x in starts:
            x = np.asarray(x)
            p0, g0 = point(x, grad=True, source=stage + '-start')

            def fun(k):
                if np.array_equal(k, x):
                    return (p0 / base, g0 / base)
                p, g = point(k, grad=True, source=stage)
                return (p / base, g / base)
            r = minimize(fun, x, jac=True, method='L-BFGS-B', options=dict(maxiter=40, maxls=12, ftol=0.0001, gtol=0.0002))
            out['local'].append(dict(stage=stage, start=x, start_pressure=p0, k=(r.x + 0.5) % 1 - 0.5, pressure=float(r.fun * base), success=bool(r.success), message=str(r.message), iterations=int(r.nit)))
            write()

    def starts_from_points(n=3):
        starts = []
        for b in sorted(pointcache.values(), key=lambda x: x['pressure']):
            k = canonical(b['k'])
            if la.norm(k) < 0.002:
                continue
            if all((la.norm((k - z + 0.5) % 1 - 0.5) > 0.15 for z in starts)):
                starts.append(k)
            if len(starts) == n:
                break
        return starts
    if old is None:
        for k in pred['bloch_vectors']:
            point(k, source='original-19')
    stages = []
    for level in [2, 4, 8, 12]:
        if level == 12 and out.get('grid_convergence_pass'):
            break
        before = best[0]
        points = {key(k): canonical(k) for k in itertools.product(np.arange(level) / level, repeat=3)}
        points.pop(key([0, 0, 0]), None)
        negative = []
        checked = 0
        for kk, k in points.items():
            threshold = 0.995 * best[0]
            prior = next((x for x in reversed(out['grid']) if x['key'] == kk and x.get('negative') == 0 and (x['test_pressure'] >= threshold)), None)
            if prior is not None:
                continue
            t0 = time.perf_counter()
            K = f.assemble(f.Ke, k).tocsc()
            H = f.assemble(f.He, k).tocsc()
            if np.max(abs(2 * k - np.rint(2 * k))) < 1e-12:
                K = K.real.tocsc()
                H = H.real.tocsc()
            a = inertia(K, H, threshold / f.p0, 6 * f.n0 * f.ncells, 6 * (f.div - 1))
            del K, H
            row = dict(level=level, key=kk, k=k, test_pressure=threshold, **a)
            out['grid'].append(row)
            checked += 1
            if a['negative']:
                p, _ = point(k, count=2, source='grid' + str(level))
                negative.append(k)
            write()
        if level == 4:
            starts = starts_from_points() + list(np.random.default_rng(2026121303).uniform(-0.5, 0.5, (3, 3)))
            local(starts, 'G4-local')
        elif level >= 8:
            seeds = negative[:3] if negative else list(np.random.default_rng(2026121303 + level).uniform(-0.5, 0.5, (3, 3)))
            local(seeds, 'G' + str(level) + '-extra-local')
        stages.append(dict(level=level, total_unique_nonzero=len(points), new_inertia_tests=checked, negative_points=len(negative), before=before, after=best[0], relative_drop=1 - best[0] / before))
        out['stages'] = stages
        if level >= 8:
            out['grid_convergence_pass'] = stages[-1]['relative_drop'] <= 0.005
        write()
        print('GRID', tag, level, checked, 'best', best[0], 'shift', stages[-1]['relative_drop'], flush=True)
    dirs = []
    if not ac['censored']:
        dirs.append(np.asarray(ac['at_root']['direction']))
    for b in out.get('near_Gamma_directions', []):
        n = np.array(b['direction'])
        if all((abs(n @ z) < 0.98 for z in dirs)):
            dirs.append(n)
    for n in dirs:
        kdir = n @ (f.L * f.A).T
        kdir /= la.norm(kdir)
        for q in [0.004, 0.002]:
            point(q * kdir, source='small-q')
    competitors = starts_from_points(2)
    for k in competitors:
        for seed in [2026121301, 2026121302]:
            point(k, count=4, seed=seed, source='competing-four')
    check = min(best[0] / f.p0 * (1 - 0.0001), upper)
    out['schur_min_below_first'] = float(la.eigvalsh(at.gibbs(check), S.T @ at.C0 @ S)[0])
    out['schur_iterations'] = {str(k): v for k, v in at.iterations.items()}
    if best[1] == 'acoustic':
        n = np.array(ac['at_root']['direction'])
        P = np.kron(np.eye(3), n[:, None])
        C = at.tangent(best[0] / f.p0)
        _, U = la.eigh(P.T @ C @ P, P.T @ at.C0 @ P)
        grad = P @ U[:, 0]
        t = best[0] / f.p0
        A = f.Kf - t * f.Hf
        B = at.BK - t * at.BH
        rhs = B @ grad
        inv = sla.LinearOperator(A.shape, matvec=f.factor.solve, dtype=float)
        x, info = sla.cg(A, rhs, M=inv, rtol=2e-12, maxiter=10000)
        assert info == 0
        out['acoustic_reconstruction_residual'] = float(la.norm(A @ x - rhs) / la.norm(rhs))
        assert out['acoustic_reconstruction_residual'] < 1e-08
        u = np.zeros(f.ndof)
        u[f.free] = -x
        ue = u[f.dofs].copy()
        ue[:, 6:9] += f.delta @ grad.reshape(3, 3).T
        en = np.einsum('ei,eij,ej->e', ue, f.Ke, ue)
        core = f.element_distance < max(f.R / 2, f.R - max(f.data['lengths']))
        soft = f.parent_slender[f.parents] == 0.02
        stats = dict(core_energy_fraction=float(en[core].sum() / en.sum()), patch_energy_fraction=float(en[soft].sum() / en.sum()))
        cls = 'core' if stats['core_energy_fraction'] >= 0.5 else 'shell' if stats['patch_energy_fraction'] >= 0.5 else 'extended'
        best[2:4] = [cls, stats]
        np.savez_compressed(modefile, u=u, gradient=grad.reshape(3, 3), direction=n)
    final = 0.995 * best[0]
    lastlevel = stages[-1]['level']
    pts = {key(k) for k in itertools.product(np.arange(lastlevel) / lastlevel, repeat=3)} - {key([0, 0, 0])}
    covered = {x['key'] for x in out['grid'] if x['negative'] == 0 and x['test_pressure'] >= final}
    for kk in pts - covered:
        k = np.array([float(v) for v in kk.split(',')])
        K = f.assemble(f.Ke, k).tocsc()
        H = f.assemble(f.He, k).tocsc()
        a = inertia(K, H, final / f.p0, 6 * f.n0 * f.ncells, 6 * (f.div - 1))
        out['grid'].append(dict(level=lastlevel, key=kk, k=k, test_pressure=final, final_check=True, **a))
        if a['negative'] == 0:
            covered.add(kk)
    out['grid_exclusion_pass'] = pts <= covered
    out['first'] = dict(pressure=best[0], kind=best[1], k=best[4], mode_class=best[2], mode=best[3])
    out['predicted_over_actual'] = pred['p_pred'] / best[0]
    out['relative_change'] = best[0] / base - 1
    out['numerically_tied_branches'] = [x['kind'] for x in out['checks'] if abs(x['pressure'][0] / best[0] - 1) <= 0.005]
    if not ac['censored'] and abs(ac['pressure'] / best[0] - 1) <= 0.005:
        out['numerically_tied_branches'].append('acoustic')
    res = [r for x in out['checks'] for r in x['residual']] + [x['residual'] for x in out['points']]
    spreads = {}
    for kind in ['Gamma', 'free_cell']:
        values = [x['pressure'][0] for x in out['checks'] if x['kind'] == kind]
        spreads[kind] = max(values) / min(values) - 1
    for kk in {key(x['k']) for x in out['points'] if x['source'] == 'competing-four'}:
        values = [x['pressure'] for x in out['points'] if x['source'] == 'competing-four' and key(x['k']) == kk]
        spreads[kk] = max(values) / min(values) - 1
    out['extra_start_relative_spreads'] = spreads
    out['extra_start_pass'] = max(spreads.values()) < 0.005
    out['post_grid_relative_drop'] = 1 - best[0] / stages[-1]['after']
    out.update(complete=True, search_pass=out['grid_convergence_pass'] and out['grid_exclusion_pass'] and out['extra_start_pass'] and (out['post_grid_relative_drop'] <= 0.005) and (max(res) < 1e-07) and (out['schur_min_below_first'] > 0), max_residual=max(res))
    write()
    return out
