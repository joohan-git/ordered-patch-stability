from wp_common import *
from wp_gram import *
f, p_h = frame('ncj')
R = 10.0
K, Hh, njd, keys, pos = ballmats(f, R)
G = Gram(f)
G.window(R, 'j0')
Ainv = la.inv(f.A)
cr = rd(H / 'l1c_ball_crystal_ncj.json')
kn = np.array(cr['small_k'][0]['k'])
n0 = 2 * np.pi * Ainv @ kn
n0 /= la.norm(n0)
e1 = np.cross(n0, [0, 0, 1.0])
e1 /= la.norm(e1)
e2 = np.cross(n0, e1)
kred = lambda kc: (f.A @ np.asarray(kc).T).T / (2 * np.pi)
ints = np.array([(a, b, c) for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
dq = np.pi / R
out = {}
for k0 in [0.0, 1.0]:
    ks = kred(k0 * n0[None, :] + dq * (ints[:, :1] * n0[None, :] + ints[:, 1:2] * e1[None, :] + ints[:, 2:3] * e2[None, :]))
    Phi = np.column_stack([f.eigen(k, 1, True)[1][:, 0] for k in ks])
    Kg, Hg = G.gram(ks, Phi, ints)
    p, c, rank = ritz(Kg, Hg)
    cmap = {tuple(x): w for x, w in zip(map(tuple, G.cells), G.w0)}
    wk = np.repeat(np.array([cmap.get(tuple(x), 0.0) for x in keys[:, :3]]), 6)
    u = sum((c[a] * wk * bloch_fill(keys, Phi[:, a], ks[a]) for a in range(len(ks))))
    qc = (u.conj() @ (K @ u) / (u.conj() @ (Hh @ u))).real / p_h
    qs = [x @ (K @ x) / (x @ (Hh @ x)) / p_h for x in (u.real, u.imag) if x @ (Hh @ x) > 0]
    out[str(k0)] = dict(ritz_gram=float(p / p_h), complex_quotient_assembled=float(qc), real_part_quotients=[float(x) for x in qs])
    print('k0', k0, 'Ritz(Gram) %.6f  assembled complex quotient %.6f  real/imag part quotients' % (p / p_h, qc), qs, ' exact ball root 2.292133')
json.dump(out, open(HERE / 'a7_ritz_realspace.json', 'w'), indent=1)
