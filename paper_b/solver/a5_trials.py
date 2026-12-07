from wp_common import *
R = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
f, p_h = frame('ncj')
K, Hh, njd, keys, pos = ballmats(f, R)
N = K.shape[0]
r = la.norm(pos, axis=1)
t = r / R
root = rd(HERE / f'a1_gates_R{R:g}.json')['roots_k12'][0]
V = np.load(CACHE / f'ncj_R{R:g}_vec.npy')
v0 = V[:, 0]
env = dict(cos2=np.cos(np.pi * t / 2) ** 2, j0=np.sinc(t), par=1 - t * t)
cr = rd(H / 'l1c_ball_crystal_ncj.json')
kn = np.array(cr['small_k'][0]['k'])
Ainv = la.inv(f.A)
n0 = 2 * np.pi * Ainv @ kn
n0 /= la.norm(n0)
kred = lambda kc: f.A @ np.asarray(kc) / (2 * np.pi)

def forms(u):
    return (float(u @ (K @ u)), float(u @ (Hh @ u)))

def pair(a, b):
    B = np.column_stack([a, b])
    Kg = B.T @ (K @ B)
    Hg = B.T @ (Hh @ B)
    mu = la.eigvalsh(Hg, Kg)[-1]
    return 1 / mu if mu > 0 else np.inf
trials = [('acoustic n0 |k|=%.4g' % kk, kred(kk * n0), 0) for kk in [0.0157, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0, 1.2, 1.5, 2.0]]
trials += [('optical band2 n0 |k|=%.4g' % kk, kred(kk * n0), 1) for kk in [0.05, 0.5]]
trials += [('Z (0,0,1/2) band1', np.array([0, 0, 0.5]), 0), ('Gamma optical', np.zeros(3), 0), ('Gamma band2', np.zeros(3), 1)]
rows = []
span = []
print('R', R, 'N', N, 'ball root/p_h', root)
for label, k, b in trials:
    pv, U = f.eigen(k, b + 1, True)
    u = bloch_fill(keys, U[:, b], k)
    for en, g in env.items():
        a = np.repeat(g, 6) * u.real
        c = np.repeat(g, 6) * u.imag
        ka, ha = forms(a)
        kc, hc = forms(c)
        qa = ka / ha / p_h if ha > 0 else np.inf
        qc = kc / hc / p_h if hc > 0 else np.inf
        q2 = pair(a, c) / p_h if la.norm(c) > 1e-09 * la.norm(a) else qa
        rows.append(dict(label=label, k_reduced=k.tolist(), band=b, P_bloch=float(pv[b] / p_h), envelope=en, q_re=qa, q_im=qc, H_re_positive=ha > 0, H_im_positive=hc > 0, q_best_phase=float(q2)))
        if en == 'j0':
            span += [a, c] if la.norm(c) > 1e-09 * la.norm(a) else [a]
    print('%-28s P(k)=%.4f  ' % (label, pv[b] / p_h) + '  '.join(('%s: %.3f' % (x['envelope'], x['q_best_phase']) for x in rows[-3:])), flush=True)
Q, _ = np.linalg.qr(np.column_stack(span))
Kg = Q.T @ (K @ Q)
Hg = Q.T @ (Hh @ Q)
mu, Y = la.eigh(Hg, Kg)
ritz = 1 / mu[-1] / p_h
print('Ritz on %d packets: %.4f ; exact ball root %.4f' % (Q.shape[1], ritz, root))
na = sum((1 for l, _, b in trials if l.startswith('acoustic'))) * 2
Qa, _ = np.linalg.qr(np.column_stack(span[:na]))
mu = la.eigvalsh(Qa.T @ (Hh @ Qa), Qa.T @ (K @ Qa))[-1]
ritz_ac = 1 / mu / p_h
print('Ritz on acoustic-line packets only (%d): %.4f' % (na, ritz_ac))
pv, U = f.eigen(np.zeros(3), 1, True)
go = np.repeat(env['j0'], 6) * bloch_fill(keys, U[:, 0], np.zeros(3)).real
cosK = abs(go @ (K @ v0)) / np.sqrt(go @ (K @ go) * (v0 @ (K @ v0)))
m = 12
grid = np.array(list(itertools.product(range(m), repeat=3))) / m
grid = grid - np.rint(grid)
Vn = np.zeros((len(f.frac), 6, len(grid)), complex)
E = np.exp(-2j * np.pi * (keys[:, :3] @ grid.T))
vv = v0.reshape(-1, 6)
for n in range(len(f.frac)):
    s = keys[:, 3] == n
    Vn[n] = vv[s].T @ E[s]
S = (abs(Vn) ** 2).sum((0, 1))
S /= S.sum()
o = np.argsort(-S)[:5]
print('ball mode: K-cosine with j0*Gamma-optical %.4f; top lattice-Fourier weights (12^3 grid):' % cosK, [(grid[i].round(3).tolist(), round(float(S[i]), 3)) for i in o])
json.dump(dict(R=R, ndof=N, ball_root=root, rows=rows, ritz_all=float(ritz), ritz_acoustic_line=float(ritz_ac), ball_mode_K_cosine_gamma_optical=float(cosK), ball_mode_fourier=[(grid[i].tolist(), float(S[i])) for i in o]), open(HERE / f'a5_trials_R{R:g}.json', 'w'), indent=1)
