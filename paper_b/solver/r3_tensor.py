from r3_common import *
import argparse

def path_frame(div, T):
    f = crystal(div)
    R, C, check = response_basis(f)
    ef = np.einsum('b,bel->el', S.T @ np.asarray(T).ravel(), R)
    f.Gm = list(batch_geo(np.array([e['b'] - e['a'] for e in f.elements]), ef))
    f.affine_matrices()
    at = TangentAtlas.__new__(TangentAtlas)
    at.f = f
    at.K = f.affineK
    at.H = f.affineH
    at.vol = abs(la.det(f.A))
    at.p0 = 1.0
    at.nf = len(at.K) - 9
    at.gamma = float(f.eigen([0, 0, 0], 1)[0])
    at.S = S
    at.Hpressure = at.H.copy()
    at.Hpressure[-9:, -9:] -= at.vol * volume_hessian(3)
    at.objective = False
    at.cache = {}
    return (f, at)

def torus_grid(f, n):
    rows = []
    for q in itertools.product(range(n), repeat=3):
        neg = tuple((-x % n for x in q))
        if q > neg:
            continue
        k = np.array(q) / n
        rows.append((float(f.eigen(k, 1)[0]), k))
    rows.sort(key=lambda x: x[0])
    return rows

def optimize_bloch(f, seeds):
    rows = []

    def fun(k):
        q = np.array(k) - np.rint(k)
        if la.norm(q) < 0.015:
            return 1e+30
        return float(f.eigen(q, 1)[0]) / 1e-06
    for seed in seeds:
        opt = minimize(fun, np.array(seed), method='Nelder-Mead', options=dict(maxiter=240, xatol=2e-06, fatol=2e-10))
        rows.append((float(opt.fun * 1e-06), opt.x - np.rint(opt.x)))
    return min(rows, key=lambda x: x[0])

def one(div, T, s=1.0, grid=False):
    start = time.perf_counter()
    T = np.array(T)
    f, at = path_frame(div, T)
    pd = at.pd(True)
    le = at.le()
    seeds = [[0, 0, 0.4], [0, 0.5, 0.4], [0.5, 0, 0.4], [0.5, 0.5, 0.4]]
    grids = {}
    if grid:
        for n in [8, 16]:
            rows = torus_grid(f, n)
            best = optimize_bloch(f, [x[1] for x in rows[:3]])
            grids[str(n)] = dict(p_grid=rows[0][0], p_refined=best[0], k=best[1], points=len(rows))
            seeds.append(best[1])
    b, k = optimize_bloch(f, seeds)
    val, v = f.eigen(k, 1, vectors=True)
    K = f.assemble([e['K'] for e in f.elements], k)
    H = -f.assemble(f.Gm, k)
    kv = K @ v[:, 0]
    hv = H @ v[:, 0]
    res = float(la.norm(kv - val[0] * hv) / (la.norm(kv) + val[0] * la.norm(hv)))
    Halt = at.Hpressure.copy()
    Halt[-9:, -9:] += at.vol * np.kron(np.eye(3), T + np.eye(3))
    pp_alt = first_root(*restricted(at.K, Halt, S))
    return dict(div=div, s=s, T=T, p_PD=pd['bound'], PD_mode=pd['strain_mode'], p_PD_Green_deviatoric=pp_alt, p_LE=le['bound'], LE_censored=le['censored_by_gamma'], LE_direction=le['direction'], p_gamma=at.gamma, p_bloch=b, k=k, p_loc=min(b, le['bound'], at.gamma), p_PD_applied=pd['bound'] / s, p_loc_applied=min(b, le['bound'], at.gamma) / s, grids=grids, bloch_residual=res)

def main(L, div, full_grid=False):
    inc = read(HERE / f'r3_inclusion_L{L}_d{div}.json')
    pc = inc['variable_cell']['pressure'][0]
    out = dict(L=L, div=div, pc=pc, PD_convention=__doc__, paths=[])
    w = next((w for w in inc['windows'] if w['radius'] == 2.0))
    paths = [('primary_r2', w['s'], w['normalized_path'])]
    if div == 2:
        paths += [(f"r{w['radius']:g}", w['s'], w['normalized_path']) for w in inc['windows'] if w['radius'] != 2.0]
        fit = np.array(w['wrench_fit_sigma'])
        sf = -np.trace(fit) / 3
        paths += [('wrench_fit_r2', sf, fit / sf), ('hydro', 1.0, -np.eye(3))]
    for name, s, T in paths:
        row = one(div, T, s, full_grid and name == 'primary_r2')
        row['name'] = name
        row.update(rho_1=s * pc / row['p_PD'], rho_loc=s * pc / row['p_loc'], eta=(s * pc - row['p_PD']) / (row['p_loc'] - row['p_PD']))
        out['paths'].append(row)
        dump(HERE / f'r3_tensor_L{L}_d{div}.json', out)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--div', type=int, default=2)
    ap.add_argument('--full-grid', action='store_true')
    a = ap.parse_args()
    main(a.L, a.div, a.full_grid)
