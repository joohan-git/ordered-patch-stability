from wp_common import *
from wp_gram import *
f, p_h = frame('ncj')
G = Gram(f)
Ainv = la.inv(f.A)
kred = lambda kc: (f.A @ np.asarray(kc).T).T / (2 * np.pi)
kz = 2 * np.pi * Ainv @ np.array([0, 0, 0.5])
n0 = kz / la.norm(kz)
e1 = np.cross(n0, [1.0, 0, 0])
e1 /= la.norm(e1)
e2 = np.cross(n0, e1)
ints = np.array([(a, b, c) for a in range(-1, 2) for b in range(-3, 4) for c in range(-3, 4)])
out = {}

def basis(R, npool):
    dq = 0.5 * np.pi / R
    ks = kred(kz[None, :] + dq * (ints[:, :1] * n0[None, :] + ints[:, 1:2] * e1[None, :] + ints[:, 2:3] * e2[None, :]))
    Phi = np.column_stack([f.eigen(k, 1, True)[1][:, 0] for k in ks])
    Us, sv, _ = la.svd(Phi, full_matrices=False)
    Psi = Us[:, :npool]
    return (np.repeat(ks, npool, axis=0), np.repeat(ints, npool, axis=0), np.tile(Psi, (1, len(ks))))
R = 10.0
G.window(R, 'j0')
ksr, intr, Phr = basis(R, 16)
Kg, Hg = G.gram(ksr, Phr, intr)
p, c, rank = ritz(Kg, Hg, 1e-09)
K, Hh, njd, keys, pos = ballmats(f, R)
cmap = {tuple(x): w for x, w in zip(map(tuple, G.cells), G.w0)}
wk = np.repeat(np.array([cmap.get(tuple(x), 0.0) for x in keys[:, :3]]), 6)
u = np.zeros(K.shape[0], complex)
for a in range(len(ksr)):
    u += c[a] * wk * bloch_fill(keys, Phr[:, a], ksr[a])
qc = (u.conj() @ (K @ u) / (u.conj() @ (Hh @ u))).real / p_h
qs = [float(x @ (K @ x) / (x @ (Hh @ x)) / p_h) for x in (u.real, u.imag) if x @ (Hh @ x) > 0]
out['R10'] = dict(ritz_gram=float(p / p_h), assembled_complex=float(qc), assembled_real_parts=qs, exact_ball_root=2.292133269)
print('R=10 Z pooled: Ritz(Gram) %.6f, assembled quotient %.6f, real/imag' % (p / p_h, qc), qs, 'exact root 2.292133', flush=True)
del K, Hh
gc.collect()
R = 40.0
G.window(R, 'j0')
out['R40'] = []
for npool in [8, 12, 16, 24]:
    ksr, intr, Phr = basis(R, npool)
    Kg, Hg = G.gram(ksr, Phr, intr)
    for tol in [1e-07, 1e-09, 1e-11]:
        p, c, rank = ritz(Kg, Hg, tol)
        chk = (c.conj() @ Kg @ c / (c.conj() @ Hg @ c)).real / p_h
        out['R40'].append(dict(npool=npool, tol=tol, ritz=float(p / p_h), rank=rank, check=float(chk)))
        print('R=40 npool', npool, 'tol', tol, 'ritz %.5f rank %d recomputed %.5f' % (p / p_h, rank, chk), flush=True)
json.dump(out, open(HERE / 'a10_pool_check.json', 'w'), indent=1)
