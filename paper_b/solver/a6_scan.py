from wp_common import *
from wp_gram import *
net = os.environ.get('NET', 'ncj')
Rs = [float(x) for x in os.environ.get('RS', '6 10 14 20 30 40').split()]
k0s = [float(x) for x in os.environ.get('K0', '0.4 0.7 1.0 1.4 1.8').split()]
npar = int(os.environ.get('NPAR', '3'))
nperp = int(os.environ.get('NPERP', '2'))
cq = float(os.environ.get('CQ', '1.0'))
shape = os.environ.get('SHAPE', 'j0')
tag = os.environ.get('TAG', 'base')
f, p_h = frame(net)
G = Gram(f)
Ainv = la.inv(f.A)
cr = rd(H / f'l1c_ball_crystal_{net}.json')
kn = np.array(cr['small_k'][0]['k'])
n0 = 2 * np.pi * Ainv @ kn
n0 /= la.norm(n0)
CEN = os.environ.get('CENTER')
kc_cen = np.zeros(3)
if CEN:
    kc_cen = 2 * np.pi * Ainv @ np.array([float(x) for x in CEN.split()])
    n0 = kc_cen / la.norm(kc_cen) if la.norm(kc_cen) > 0 else np.array([float(x) for x in os.environ.get('AXIS', '1 0 0').split()])
e1 = np.cross(n0, [1.0, 0, 0] if abs(n0[2]) > 0.9 else [0, 0, 1.0])
e1 /= la.norm(e1)
e2 = np.cross(n0, e1)
kred = lambda kc: (f.A @ np.asarray(kc).T).T / (2 * np.pi)
ints = np.array([(a, b, c) for a in range(-npar, npar + 1) for b in range(-nperp, nperp + 1) for c in range(-nperp, nperp + 1)])
path = HERE / f'a6_scan_{net}_{tag}.json'
out = rd(path) if path.exists() else dict(net=net, p_h=p_h, n0=n0.tolist(), center_reduced=CEN, npar=npar, nperp=nperp, cq=cq, shape=shape, rows=[])
for R in Rs:
    t = time.perf_counter()
    nc = G.window(R, shape)
    dq = cq * np.pi / R
    Dm = kred(dq * np.array([n0, e1, e2]))
    rng = (2 * npar, 2 * nperp, 2 * nperp)
    pre = G.Fgrid(Dm, rng) + (rng,)
    for k0 in k0s:
        if any((r['R'] == R and r['k0'] == k0 for r in out['rows'])):
            continue
        kc = kc_cen[None, :] + k0 * n0[None, :] + dq * (ints[:, :1] * n0[None, :] + ints[:, 1:2] * e1[None, :] + ints[:, 2:3] * e2[None, :])
        ks = kred(kc)
        Pk = []
        Phi = np.zeros((f.ndof, len(ks)), complex)
        for a, k in enumerate(ks):
            pv, U = f.eigen(k, 1, True)
            Pk.append(pv[0] / p_h)
            Phi[:, a] = U[:, 0]
        npool = int(os.environ.get('POOL', '0'))
        Kg1, Hg1 = G.gram(ks, Phi, ints, pre)
        if npool:
            Us, sv, _ = la.svd(Phi, full_matrices=False)
            m = min(npool, int((sv > 1e-06 * sv[0]).sum()))
            Psi = Us[:, :m]
            ksr = np.repeat(ks, m, axis=0)
            intr = np.repeat(ints, m, axis=0)
            Phr = np.tile(Psi, (1, len(ks)))
            Kg, Hg = G.gram(ksr, Phr, intr, pre)
            pp, cc, rk = ritz(Kg, Hg, 1e-09)
            pool = dict(npol=m, p=float(pp / p_h), rank=rk, sv_tail=float(sv[m - 1] / sv[0]))
        else:
            pool = None
        Kg, Hg = (Kg1, Hg1)
        c0 = int(np.where((ints == 0).all(1))[0][0])
        single = float((Kg[c0, c0] / Hg[c0, c0]).real / p_h) if Hg[c0, c0].real > 0 else None
        res = {}
        for tol in [1e-08, 1e-10]:
            p, c, rank = ritz(Kg, Hg, tol)
            chk = float((c.conj() @ Kg @ c / (c.conj() @ Hg @ c)).real / p_h)
            res[str(tol)] = dict(p=float(p / p_h), rank=rank, check=chk)
        row = dict(pool=pool, R=R, k0=k0, cells=nc, nbasis=len(ks), dq=dq, P_center=float(Pk[c0]), P_min_grid=float(min(Pk)), P_max_grid=float(max(Pk)), single_packet=single, ritz=res['1e-08']['p'], ritz_tol10=res['1e-10']['p'], rank=res['1e-08']['rank'])
        out['rows'].append(row)
        json.dump(out, open(path, 'w'), indent=1)
        if pool:
            print('   pooled-polarization Ritz (npol %d, rank %d): %.4f' % (pool['npol'], pool['rank'], pool['p']), flush=True)
