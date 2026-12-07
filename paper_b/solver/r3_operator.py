from r3_common import *
import argparse
from computations.common.bloch_frame import beam_matrix

def geometry(L, div):
    d = data_cco()
    A = d['A']
    cells = np.array(list(np.ndindex(L, L, L)))
    n0 = len(d['frac'])
    m0 = len(d['edges'])
    pos = (cells[:, None, :] + d['frac'][None, :, :]).reshape(-1, 3)
    pi = np.tile([e[0] for e in d['edges']], L ** 3) + np.repeat(np.arange(L ** 3) * n0, m0)
    dest = cells[:, None, :] + np.array([e[2] for e in d['edges']])[None, :, :]
    target = np.ravel_multi_index(tuple(np.moveaxis(dest % L, -1, 0)), (L, L, L)).ravel()
    pj = target * n0 + np.tile([e[1] for e in d['edges']], L ** 3)
    df = np.tile(np.array([d['frac'][j] + sh - d['frac'][i] for i, j, sh in d['edges']]), (L ** 3, 1))
    distance = lambda x: la.norm(((x - L / 2 + L / 2) % L - L / 2) @ A, axis=-1)
    parentd = distance(pos[pi] + df / 2)
    ids = [pi]
    virtual = np.arange(len(pos), len(pos) + len(pi) * (div - 1)).reshape(-1, div - 1)
    extra = (pos[pi, None, :] + df[:, None, :] * np.arange(1, div)[None, :, None] / div).reshape(-1, 3)
    pos = np.vstack([pos, extra])
    ids.extend([virtual[:, h] for h in range(div - 1)])
    ids.append(pj)
    ids = np.array(ids).T
    ei = ids[:, :-1].ravel()
    ej = ids[:, 1:].ravel()
    dofs = np.hstack([6 * ei[:, None] + np.arange(6), 6 * ej[:, None] + np.arange(6)])
    return (pos, dofs, np.repeat(df @ A / div, div, axis=0), np.repeat(parentd, div), distance(pos), np.tile(np.arange(m0 * div), L ** 3))

def extreme(A, K, whiches=('SA', 'LA')):
    fac = sla.splu(K.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0)
    inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=float)
    vals = []
    for which in whiches:
        vals.append(float(sla.eigsh(A, k=1, M=K, Minv=inv, which=which, tol=2e-10, ncv=40, maxiter=3000, v0=np.random.default_rng(77).normal(size=K.shape[0]), return_eigenvectors=False)[0]))
    return vals

def main(L, div):
    start = time.perf_counter()
    inc = read(HERE / f'r3_inclusion_L{L}_d{div}.json')
    data = np.load(HERE / f'r3_mode_L{L}_d{div}.npz')
    ef = data['full_wrenches_per_p']
    pos, dofs, delta, ed, nd, typ = geometry(L, div)
    assert np.max(abs(ed - data['element_distance'])) < 1e-12
    f = crystal(div)
    Rforce, C, _ = response_basis(f)
    w = next((x for x in inc['windows'] if x['radius'] == 2.0))
    sig = np.array(w['sigma_per_applied'])
    s = w['s']
    prediction = np.einsum('b,bel->el', S.T @ sig.ravel(), Rforce)
    tensor = read(HERE / f'r3_tensor_L{L}_d{div}.json')['paths'][0]
    pstar = tensor['p_loc'] / s
    rows = []
    for rw in [1.0, 1.5, 2.0, 2.5, 3.0]:
        ids = (6 * np.flatnonzero(nd < rw)[:, None] + np.arange(6)).ravel()
        lookup = np.full(len(pos) * 6, -1)
        lookup[ids] = np.arange(len(ids))
        touched = np.any(lookup[dofs] >= 0, axis=1)
        ds = dofs[touched]
        dd = delta[touched]
        ty = typ[touched]
        slim = np.where(ed[touched] <= inc['R'], 0.02, 0.03)
        cache = {}
        ke = []
        for et, d, sl in zip(ty, dd, slim):
            key = (et, sl)
            if key not in cache:
                cache[key] = beam_matrix(np.zeros(3), d, sl * la.norm(d) * div)
            ke.append(cache[key])
        hp = -batch_geo(dd, prediction[ty])
        hi = -batch_geo(dd, ef[touched])
        rr = lookup[np.repeat(ds, 12, axis=1).ravel()]
        cc = lookup[np.tile(ds, (1, 12)).ravel()]
        keep = (rr >= 0) & (cc >= 0)

        def assemble(v):
            return sp.coo_matrix((np.array(v).ravel()[keep], (rr[keep], cc[keep])), shape=(len(ids), len(ids))).tocsc()
        K = assemble(ke)
        DH = assemble(hi - hp)
        lo, hi0 = extreme(DH, K)
        muP = extreme(assemble(hp), K, ('LA',))[0]
        muI = extreme(assemble(hi), K, ('LA',))[0]
        relmu = max(abs(lo), abs(hi0)) / muP
        row = dict(radius=rw, dofs=len(ids), inside_code_core=rw <= max(0.5 * inc['R'], inc['R'] - max(data_cco()['lengths'])), eig_min=lo, eig_max=hi0, energy_bound_at_p_loc=pstar * max(abs(lo), abs(hi0)), reference_support_pressure=1 / muP, actual_support_pressure=1 / muI, reference_support_over_p_loc=1 / muP / pstar, transfer_extreme_eigenvalue_relative_bound=relmu, transfer_support_root_relative_bound=relmu / (1 - relmu), actual_support_root_relative_difference=muP / muI - 1)
        assert abs(muP / muI - 1) <= row['transfer_support_root_relative_bound'] + 1e-10
        rows.append(row)
        print('OPERATOR', L, div, row, flush=True)
    out = dict(L=L, div=div, p_loc_applied=pstar, primary_tensor=sig, rows=rows)
    dump(HERE / f'r3_operator_L{L}_d{div}.json', out)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--div', type=int, default=2)
    a = ap.parse_args()
    main(a.L, a.div)
