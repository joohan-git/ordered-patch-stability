from wp_common import *
R = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
out = dict(R=R)
NET = os.environ.get('NET', 'ncj')
f, p_h = frame(NET)
out['p_h'] = p_h
t = time.perf_counter()
K, Hh, njd, keys, pos = ballmats(f, R)
N = K.shape[0]
out['ndof'] = N
Kc = K.tocsc()
lu = sla.splu(Kc, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
inv = sla.LinearOperator(K.shape, matvec=lu.solve, dtype=float)
vals, V = sla.eigsh(Hh, k=1, M=K, Minv=inv, which='LA', tol=3e-10, maxiter=8000, ncv=28, v0=np.random.default_rng(20261201).normal(size=N))
out['root_k1'] = float(1 / vals[0] / p_h)
print('k=1 root/p_h', out['root_k1'], flush=True)
vals, V = sla.eigsh(Hh, k=12, M=K, Minv=inv, which='LA', tol=1e-10, maxiter=20000, ncv=60, v0=np.random.default_rng(7).normal(size=N))
o = np.argsort(-vals)
vals = vals[o]
V = V[:, o]
out['roots_k12'] = (1 / vals / p_h).tolist()
print('12 lowest roots/p_h', 1 / vals / p_h, flush=True)
np.save(CACHE / f'{NET}_R{R:g}_vec.npy', V[:, :6])
del lu, inv
gc.collect()

def inertia(p):
    M = (K - p * Hh).tocsc()
    l = sla.splu(M, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
    same = bool(np.all(l.perm_r == l.perm_c))
    d = l.U.diagonal()
    neg = int((d < 0).sum())
    del l
    gc.collect()
    return (neg, same, float(abs(d).min()))
roots = np.array(out['roots_k12'])
out['inertia'] = []
for fac in [0.5, 0.9, 0.98, 0.999]:
    n, same, dm = inertia(fac * roots[0] * p_h)
    out['inertia'].append(dict(p_over_ph=fac * roots[0], negative=n, no_row_pivot=same))
for j in [0, 1, 3, 7]:
    p = (roots[j] + roots[j + 1]) / 2
    if roots[j + 1] / roots[j] - 1 < 1e-07:
        continue
    n, same, dm = inertia(p * p_h)
    out['inertia'].append(dict(p_over_ph=p, negative=n, expected=j + 1, no_row_pivot=same))
    print('inertia p=', p, 'neg', n, 'expected', j + 1, same, flush=True)
el = max((la.norm(e['b'] - e['a']) for e in f.elements))
r = la.norm(pos, axis=1)
interior = np.repeat(r < R - 1.01 * el - 1e-09, 6)
print('interior nodes', int(interior.sum() / 6), 'of', len(pos))
cr = rd(H / f'l1c_ball_crystal_{NET}.json')
kn = np.array(cr['small_k'][0]['k'])
kn /= la.norm(kn)
out['bloch'] = []
for k in [kn * 0.0025, kn * 0.025, kn * 0.1, kn * 0.2, kn * 0.4, np.array([0, 0, 0.5]), np.array([0.5, 0, 0]), np.array([0.125, 0.25, 0.375]), np.zeros(3)]:
    pv, U = f.eigen(k, 2, True)
    for b in range(2):
        for sgn in [1, -1]:
            u = bloch_fill(keys, U[:, b], sgn * k)
            ku = K @ u
            hu = Hh @ u
            res = la.norm((ku - pv[b] * hu)[interior]) / la.norm(ku[interior])
            row = dict(k=k.tolist(), band=b, sign=sgn, P_over_ph=float(pv[b] / p_h), interior_residual=float(res))
            out['bloch'].append(row)
            print(np.round(k, 4), b, sgn, 'P/p_h %.6f' % (pv[b] / p_h), 'interior residual %.2e' % res, flush=True)
json.dump(out, open(HERE / (f'a1_gates_R{R:g}.json' if NET == 'ncj' else f'a1_gates_{NET}_R{R:g}.json'), 'w'), indent=1)
