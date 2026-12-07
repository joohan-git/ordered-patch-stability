from r2_common import *
import scipy.sparse as sp
from computations.common.condensed_factor import CondensedFactor
import argparse, itertools, gc

def ball(f, R, return_keys=False):
    nnode = len(f.frac)
    nj = len(f.data['frac'])
    rec = la.inv(f.A)
    lim = np.ceil(R * la.norm(rec, axis=0) + np.max(abs(f.frac), axis=0) + 3).astype(int)
    dims = 2 * lim + 1
    cells = np.array(list(itertools.product(*[range(-a, a + 1) for a in lim])))
    pos = (cells[:, None, :] + f.frac[None, :, :]) @ f.A
    free = la.norm(pos, axis=2) < R
    ix = np.full(free.shape, -1, int)
    jj = np.where(free[:, :nj])
    mm = np.where(free[:, nj:])
    mm = (mm[0], mm[1] + nj)
    ix[jj] = np.arange(len(jj[0]))
    ix[mm] = len(jj[0]) + np.arange(len(mm[0]))
    N = 6 * free.sum()
    njd = 6 * len(jj[0])
    if N > int(os.environ.get('R2_MAXDOF', '90000')):
        raise MemoryError(f'compact size guard N={N}')
    rows = []
    cols = []
    kv = []
    hv = []

    def block(i, j, K, H):
        use = (i >= 0) & (j >= 0)
        i = i[use]
        j = j[use]
        nz = np.where(abs(K) + abs(H) > 1e-25)
        rows.append((6 * i[:, None] + nz[0]).ravel())
        cols.append((6 * j[:, None] + nz[1]).ravel())
        kv.append(np.broadcast_to(K[nz], (len(i), len(nz[0]))).ravel())
        hv.append(np.broadcast_to(H[nz], (len(i), len(nz[0]))).ravel())
    for e, G in zip(f.elements, f.Gm):
        i = ix[:, e['i']]
        shifted = cells + e['shift'] + lim
        valid = np.all((shifted >= 0) & (shifted < dims), axis=1)
        j = np.full(len(cells), -1, int)
        j[valid] = ix[np.ravel_multi_index(shifted[valid].T, dims), e['j']]
        K = e['K']
        H = -G
        block(i, i, K[:6, :6], H[:6, :6])
        block(j, j, K[6:, 6:], H[6:, 6:])
        block(i, j, K[:6, 6:], H[:6, 6:])
        block(j, i, K[6:, :6], H[6:, :6])
    rr = np.concatenate(rows)
    cc = np.concatenate(cols)
    K = sp.coo_matrix((np.concatenate(kv), (rr, cc)), shape=(N, N)).tocsc()
    H = sp.coo_matrix((np.concatenate(hv), (rr, cc)), shape=(N, N)).tocsc()
    if return_keys:
        keys = [(*cells[c].tolist(), int(n)) for c, n in zip(*jj)] + [(*cells[c].tolist(), int(n)) for c, n in zip(*mm)]
        return (K, H, njd, keys)
    return (K, H, njd)

def solve(f, lam, R):
    t = time.perf_counter()
    K, H, nj = ball(f, R)
    build = time.perf_counter() - t
    fac = CondensedFactor(K, nj, 6)
    factor = time.perf_counter() - t - build
    inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=float)
    vals, V = sla.eigsh(H, k=1, M=K, Minv=inv, which='LA', tol=3e-09, maxiter=3000, v0=np.random.default_rng(20261201).normal(size=K.shape[0]))
    load = 1 / vals[0]
    v = V[:, 0]
    residual = la.norm(K @ v - load * (H @ v)) / (la.norm(K @ v) + abs(load) * la.norm(H @ v))
    return dict(R=R, rho=load / lam, ndof=K.shape[0], residual=residual)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--names', nargs='*')
    ap.add_argument('--radii', nargs='*', type=float, default=[6.0])
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    screen = read(HERE / 'r2_screen_web.json')['rows']
    eligible = [r for r in screen if (a.all or r.get('cone_fraction_1p05', 0) > 0.1) and r['atlas_class'] == 'PD+LE' and r.get('release_hash_match')]
    names = a.names or [r['name'] for r in sorted(eligible, key=lambda r: -r.get('cone_fraction_1p05', 0))]
    path = HERE / 'r2_compact.json'
    out = read(path) if path.exists() else dict(rows=[])
    for name in names:
        g, f, at = frame(name)
        lam = at.pd(True)['load']
        for R in a.radii:
            if any((r['name'] == name and r['R'] == R for r in out['rows'])):
                continue
            try:
                row = dict(name=name, **solve(f, lam, R))
            except Exception as e:
                row = dict(name=name, R=R, error=str(e))
            print(row, flush=True)
            out['rows'].append(row)
            dump(path, out)
            gc.collect()
