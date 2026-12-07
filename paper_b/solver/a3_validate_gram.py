from wp_common import *
from wp_gram import *
f, p_h = frame('ncj')
R = 6.0
K, Hh, njd, keys, pos = ballmats(f, R)
G = Gram(f)
nc = G.window(R, 'j0')
rng = np.random.default_rng(3)
ks = rng.uniform(-0.5, 0.5, (6, 3))
ks[0] = 0
ks[1] = [0, 0, 0.5]
Phi = np.column_stack([f.eigen(k, 2, True)[1][:, i % 2] for i, k in enumerate(ks)])
Kg, Hg = G.gram(ks, Phi)
cmap = {tuple(c): w for c, w in zip(map(tuple, G.cells), G.w0)}
wk = np.array([cmap.get(tuple(c), 0.0) for c in keys[:, :3]])
U = np.column_stack([np.repeat(wk, 6) * bloch_fill(keys, Phi[:, a], ks[a]) for a in range(len(ks))])
Kd = U.conj().T @ (K @ U)
Hd = U.conj().T @ (Hh @ U)
print('cells', nc, 'rel err K', la.norm(Kg - Kd) / la.norm(Kd), 'H', la.norm(Hg - Hd) / la.norm(Hd))
ints = np.array(list(itertools.product(range(-1, 2), repeat=3)))
D = np.array([[0.03, 0.01, 0], [0, 0.02, 0.01], [0.01, 0, 0.04]])
ks2 = np.array([0.1, 0.2, 0.05]) + ints @ D
Phi2 = np.column_stack([f.eigen(k, 1, True)[1][:, 0] for k in ks2])
rng = (2, 2, 2)
A1 = G.gram(ks2, Phi2)
A2 = G.gram(ks2, Phi2, ints, G.Fgrid(D, rng) + (rng,))
print('separable vs direct', la.norm(A1[0] - A2[0]) / la.norm(A1[0]), la.norm(A1[1] - A2[1]) / la.norm(A1[1]))
