from wp_common import *
from wp_gram import *
out = {}
f, p_h = frame('oof')
R = 6.0
K, Hh, njd, keys, pos = ballmats(f, R)
G = Gram(f)
G.window(R, 'j0')
rng = np.random.default_rng(3)
ks = rng.uniform(-0.5, 0.5, (6, 3))
ks[0] = 0
ks[1] = [0.5, 0.5, 0.5]
Phi = np.column_stack([f.eigen(k, 2, True)[1][:, i % 2] for i, k in enumerate(ks)])
Kg, Hg = G.gram(ks, Phi)
cmap = {tuple(c): w for c, w in zip(map(tuple, G.cells), G.w0)}
wk = np.array([cmap.get(tuple(c), 0.0) for c in keys[:, :3]])
U = np.column_stack([np.repeat(wk, 6) * bloch_fill(keys, Phi[:, a], ks[a]) for a in range(len(ks))])
Kd = U.conj().T @ (K @ U)
Hd = U.conj().T @ (Hh @ U)
out['oof_gram_rel_err'] = [float(la.norm(Kg - Kd) / la.norm(Kd)), float(la.norm(Hg - Hd) / la.norm(Hd))]
print('oof Gram rel err', out['oof_gram_rel_err'])
v0 = np.load(CACHE / 'oof_R6_vec.npy')[:, 0]
m = 12
grid = np.array(list(itertools.product(range(m), repeat=3))) / m
grid = grid - np.rint(grid)
E = np.exp(-2j * np.pi * (keys[:, :3] @ grid.T))
vv = v0.reshape(-1, 6)
S = np.zeros(len(grid))
for n in range(len(f.frac)):
    s = keys[:, 3] == n
    S += (abs(vv[s].T @ E[s]) ** 2).sum(0)
S /= S.sum()
o = np.argsort(-S)[:8]
out['oof_ball_mode_fourier'] = [(grid[i].tolist(), float(S[i])) for i in o]
print('oof ball mode Fourier top', [(grid[i].round(3).tolist(), round(float(S[i]), 3)) for i in o])
t = la.norm(pos, axis=1) / R
for lab, k in [('R (1/2,1/2,1/2)', [0.5, 0.5, 0.5]), ('Gamma', [0, 0, 0])]:
    pv, Ub = f.eigen(k, 2, True)
    B = np.column_stack([x for b in range(2) for x in ((np.repeat(np.sinc(t), 6) * bloch_fill(keys, Ub[:, b], k)).real, (np.repeat(np.sinc(t), 6) * bloch_fill(keys, Ub[:, b], k)).imag) if la.norm(x) > 1e-09])
    Q, _ = np.linalg.qr(B)
    proj = Q @ la.solve(Q.T @ (K @ Q), Q.T @ (K @ v0))
    c = np.sqrt(proj @ (K @ proj) / (v0 @ (K @ v0)))
    out['oof_Kcos_' + lab] = float(c)
    print('oof ball mode K-cosine with j0 x', lab, 'bands 1-2 (P=%s): %.4f' % (np.round(pv / p_h, 4), c))
del K, Hh
gc.collect()
f, p_h = frame('ncj')
G = Gram(f)
Ainv = la.inv(f.A)
kred = lambda kc: (f.A @ np.asarray(kc).T).T / (2 * np.pi)
R = 40.0
G.window(R, 'j0')
kz = 2 * np.pi * Ainv @ np.array([0, 0, 0.5])
n0 = kz / la.norm(kz)
e1 = np.cross(n0, [1.0, 0, 0])
e1 /= la.norm(e1)
e2 = np.cross(n0, e1)
ints = np.array([(a, b, c) for a in range(-1, 2) for b in range(-3, 4) for c in range(-3, 4)])
dq = 0.5 * np.pi / R
ks = kred(kz[None, :] + dq * (ints[:, :1] * n0[None, :] + ints[:, 1:2] * e1[None, :] + ints[:, 2:3] * e2[None, :]))
Phi = np.column_stack([f.eigen(k, 1, True)[1][:, 0] for k in ks])
Us, sv, _ = la.svd(Phi, full_matrices=False)
Psi = Us[:, :16]
ksr = np.repeat(ks, 16, axis=0)
intr = np.repeat(ints, 16, axis=0)
Phr = np.tile(Psi, (1, len(ks)))
Kg, Hg = G.gram(ksr, Phr, intr)
for tol in [1e-07, 1e-09]:
    p, c, rank = ritz(Kg, Hg, tol)
    C = c.reshape(len(ks), 16)
    lim = np.abs(G.cells).max(0) + 2
    dims = 2 * lim + 1
    idx = np.ravel_multi_index((G.cells + lim).T, dims)
    u = np.zeros((int(np.prod(dims)), f.ndof), complex)
    pol = Psi @ C.T
    for st in range(0, len(G.cells), 20000):
        cc = G.cells[st:st + 20000]
        u[idx[st:st + 20000]] = G.w0[st:st + 20000, None] * (np.exp(2j * np.pi * (cc @ ks.T)) @ pol.T)
    allc = np.stack(np.unravel_index(np.arange(len(u)), dims), -1)
    ek = eh = 0.0
    for e, Gm in zip(f.elements, f.Gm):
        sh = allc + np.asarray(e['shift'])
        ok = np.all((sh >= 0) & (sh < dims), axis=1)
        j = np.ravel_multi_index(sh[ok].T, dims)
        d = np.concatenate([u[ok][:, e['di']], u[j][:, e['dj']]], axis=1)
        ek += np.einsum('ni,ij,nj->', d.conj(), e['K'], d).real
        eh += np.einsum('ni,ij,nj->', d.conj(), -Gm, d).real
    out[f'R40_tol{tol}'] = dict(ritz_gram=float(p / p_h), element_sum=float(ek / eh / p_h), H_positive=bool(eh > 0))
    del u
    gc.collect()
json.dump(out, open(HERE / 'a11_final_checks.json', 'w'), indent=1)
