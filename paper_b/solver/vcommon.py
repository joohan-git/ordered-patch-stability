import sys, os, json, itertools, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(HERE))
os.environ.setdefault('R2_MAXDOF', '160000')
from s1_common import ec_graph, hydrate_ec
import numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
from r2_common import ConsistentFrame, ConsistentAtlas
from computations.common.condensed_factor import CondensedFactor

def ball(f, R, centre=None, rule='nodes'):
    c0 = np.zeros(3) if centre is None else np.asarray(centre, float)
    nj = len(f.data['frac'])
    rec = la.inv(f.A)
    lim = np.ceil((R + la.norm(c0)) * la.norm(rec, axis=0) + np.max(abs(f.frac), axis=0) + 3).astype(int)
    dims = 2 * lim + 1
    cells = np.array(list(itertools.product(*[range(-a, a + 1) for a in lim])))
    pos = (cells[:, None, :] + f.frac[None, :, :]) @ f.A - c0
    dist = la.norm(pos, axis=2)

    def other(e):
        shifted = cells + e['shift'] + lim
        valid = np.all((shifted >= 0) & (shifted < dims), axis=1)
        tgt = np.full(len(cells), -1, int)
        tgt[valid] = np.ravel_multi_index(shifted[valid].T, dims)
        return (tgt, valid)
    if rule == 'nodes':
        free = dist < R
    else:
        soft = dist <= R
        soft[:, :nj] = False
        bad = np.zeros(dist.shape, bool)
        for e in f.elements:
            tgt, valid = other(e)
            if e['i'] < nj:
                s = np.zeros(len(cells), bool)
                s[valid] = soft[tgt[valid], e['j']]
                bad[:, e['i']] |= ~s
            else:
                col = bad[:, e['j']].copy()
                np.logical_or.at(col, tgt[valid], ~soft[valid, e['i']])
                bad[:, e['j']] = col
        free = soft.copy()
        free[:, :nj] = ~bad[:, :nj]
    ix = np.full(free.shape, -1, int)
    jj = np.where(free[:, :nj])
    mm = np.where(free[:, nj:])
    mm = (mm[0], mm[1] + nj)
    ix[jj] = np.arange(len(jj[0]))
    ix[mm] = len(jj[0]) + np.arange(len(mm[0]))
    N = 6 * free.sum()
    if N > int(os.environ['R2_MAXDOF']):
        raise MemoryError(f'N={N}')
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
        tgt, valid = other(e)
        j = np.full(len(cells), -1, int)
        j[valid] = ix[tgt[valid], e['j']]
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
    return (K, H, 6 * len(jj[0]))

def solve(f, lam, R, centre=None, rule='nodes'):
    K, H, nj = ball(f, R, centre, rule)
    if nj == 0 or nj == K.shape[0]:
        inv = sla.LinearOperator(K.shape, matvec=sla.splu(K).solve, dtype=float)
    else:
        fac = CondensedFactor(K, nj, 6)
        inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=float)
    vals, V = sla.eigsh(H, k=1, M=K, Minv=inv, which='LA', tol=3e-09, maxiter=3000, v0=np.random.default_rng(20261201).normal(size=K.shape[0]))
    return (float(1 / vals[0] / lam), K.shape[0])

def crystal(name):
    f = ConsistentFrame(name, 0.02, 2, hydrate_ec(ec_graph(name)))
    at = ConsistentAtlas(f)
    return (f, at)
