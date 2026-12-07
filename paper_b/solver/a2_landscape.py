from wp_common import *
from scipy.optimize import minimize
NET = os.environ.get('NET', 'ncj')
f, p_h = frame(NET)
Ainv = la.inv(f.A)

def kred(kc):
    return f.A @ np.asarray(kc) / (2 * np.pi)

def P(kc, count=1):
    return f.eigen(kred(kc), count) / p_h
cr = rd(H / f'l1c_ball_crystal_{NET}.json')
kn = np.array(cr['small_k'][0]['k'])
n0 = 2 * np.pi * Ainv @ kn
n0 /= la.norm(n0)
print('soft dir (cart)', n0, 'stored', cr['acoustic']['at_root']['direction'])
out = dict(n0=n0.tolist())
M = 3000
i = np.arange(M) + 0.5
z = 1 - 2 * i / M
ph = np.pi * (1 + 5 ** 0.5) * i
D = np.c_[np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z]
for kk in [0.05, 0.2, 0.5]:
    v = np.array([P(kk * d)[0] for d in D])
    j = np.argmin(v)
    out[f'sphere_k{kk}'] = dict(min=float(v.min()), argmin=D[j].tolist(), frac_below={str(t): float((v < t).mean()) for t in [1.05, 1.1, 1.25, 1.5, 2.0, 2.26]}, max=float(v.max()), median=float(np.median(v)))
    print('|k|', kk, out[f'sphere_k{kk}'], flush=True)
    np.save(CACHE / f'sphere_{NET}_k{kk}.npy', np.c_[D, v])

def ang(t, kk, nc):
    e1 = np.cross(nc, [0, 0, 1.0])
    e1 /= la.norm(e1)
    e2 = np.cross(nc, e1)
    d = nc + t[0] * e1 + t[1] * e2
    d /= la.norm(d)
    return d
for kk in [0.05, 0.2, 0.5, 0.8, 1.2]:
    o = minimize(lambda t: P(kk * ang(t, kk, n0))[0], [0, 0], method='Nelder-Mead', options=dict(xatol=1e-07, fatol=1e-12))
    nc = ang(o.x, kk, n0)
    Pm = o.fun
    h = 0.02
    Hs = np.zeros((2, 2))
    g = lambda a, b: P(kk * ang([a, b], kk, nc))[0]
    Hs[0, 0] = (g(h, 0) + g(-h, 0) - 2 * Pm) / h ** 2
    Hs[1, 1] = (g(0, h) + g(0, -h) - 2 * Pm) / h ** 2
    Hs[0, 1] = Hs[1, 0] = (g(h, h) + g(-h, -h) - g(h, -h) - g(-h, h)) / (4 * h * h)
    prof = [(float(t), float(g(t, 0)), float(g(0, t))) for t in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]]
    out[f'soft_k{kk}'] = dict(P=float(Pm), dir=nc.tolist(), angular_hessian_half=(0.5 * la.eigvalsh(Hs)).tolist(), profile=prof, bands=P(kk * nc, 4).tolist())
    print('|k|', kk, 'Pmin', Pm, 'dir', nc, 'A=(1/2)d2P/dtheta2', 0.5 * la.eigvalsh(Hs), '\n  profile(theta,P e1,P e2)', prof, flush=True)
disp = [(float(kk), P(kk * n0, 3).tolist()) for kk in [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]]
out['dispersion'] = disp
for kk, v in disp:
    print('k', kk, 'P', v, '(P1-1)/k^2', (v[0] - 1) / kk ** 2)
json.dump(out, open(HERE / ('a2_landscape.json' if NET == 'ncj' else f'a2_landscape_{NET}.json'), 'w'), indent=1)
