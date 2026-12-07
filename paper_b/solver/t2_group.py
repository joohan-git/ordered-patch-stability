import os, sys
for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'S1_THREADS']:
    os.environ[k] = '1'
sys.dont_write_bytecode = True
from pathlib import Path
import json, csv, time, hashlib, itertools
from collections import Counter
import numpy as np
import scipy.linalg as la
from scipy.spatial import cKDTree
import gemmi, psutil
P = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parent
W = Path(__file__).resolve().parent

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

def dump(name, x):
    (P / name).write_text(json.dumps(x, indent=2, default=plain), encoding='utf-8')

def canon(i, j, s):
    return min((int(i), int(j), *map(int, s)), (int(j), int(i), *map(int, -np.asarray(s))))

def geometry(g, L=8, div=2):
    A = np.array(g['A'])
    fr = np.array(g.get('frac', g.get('fractional_nodes')))
    ed = g['edges']
    n0 = len(fr)
    m0 = len(ed)
    cells = np.array(list(np.ndindex(L, L, L)))
    pos = (cells[:, None, :] + fr).reshape(-1, 3)
    pi = np.tile([e[0] for e in ed], L ** 3) + np.repeat(np.arange(L ** 3) * n0, m0)
    dst = cells[:, None, :] + np.array([e[2] for e in ed])[None, :, :]
    pj = np.ravel_multi_index(tuple(np.moveaxis(dst % L, -1, 0)), (L, L, L)).ravel() * n0 + np.tile([e[1] for e in ed], L ** 3)
    sh = (dst // L).reshape(-1, 3)
    delta = np.tile(np.array([fr[j] + s - fr[i] for i, j, s in ed]), (L ** 3, 1))
    cen = np.full(3, L / 2)
    height = min(1 / la.norm(la.inv(A), axis=0))
    R = 0.34 * L * height

    def dist(x):
        return la.norm(((x - cen + L / 2) % L - L / 2) @ A, axis=-1)
    if min(dist(cells + 0.5)) > 0.22 * L * height:
        cen += 0.5
    soft = dist(pos[pi] + delta / 2) <= R
    return dict(A=A, fr=fr, edges=ed, n0=n0, m0=m0, cells=cells, pos=pos, pi=pi, pj=pj, sh=sh, delta=delta, cen=cen, R=R, soft=soft, L=L, div=div)

def operations(geo, g):
    A, fr, pos, pi, pj, sh = [geo[k] for k in ['A', 'fr', 'pos', 'pi', 'pj', 'sh']]
    L = geo['L']
    div = geo['div']
    originals = {canon(i, j, s): (h, tuple((int(i), int(j), *map(int, s)))) for h, (i, j, s) in enumerate(zip(pi, pj, sh))}
    assert len(originals) == len(pi)
    tree = cKDTree(pos % L, boxsize=L)
    out = []
    reject = []
    seen = set()
    sg = gemmi.find_spacegroup_by_name(g.get('space_group') or g['setting'])
    for op in sg.operations():
        D = np.array(op.rot, dtype=float).T / op.DEN
        key = tuple(D.ravel())
        if key in seen:
            continue
        seen.add(key)
        centers = geo.get('centers', np.asarray([geo['cen']]))
        for target in centers:
            t = target - centers[0] @ D
            Q = (la.inv(A) @ D @ A).T
            if la.norm(Q.T @ Q - np.eye(3)) > 1e-07:
                reject.append('non-isometry')
                continue
            new = pos @ D + t
            err, perm = tree.query(new % L)
            if max(err) > 1e-07 or len(np.unique(perm)) != len(pos):
                reject.append('center not a graph site symmetry')
                continue
            off = np.rint((new - pos[perm]) / L).astype(int)
            pm = []
            rev = []
            ok = True
            for i, j, s in zip(pi, pj, sh):
                ss = np.rint(s @ D + off[j] - off[i]).astype(int)
                direct = (int(perm[i]), int(perm[j]), *map(int, ss))
                hit = originals.get(canon(perm[i], perm[j], ss))
                if hit is None:
                    ok = False
                    break
                h, orig = hit
                pm.append(h)
                rev.append(direct != orig)
            if not ok:
                reject.append('edge mismatch')
                continue
            pm = np.array(pm)
            rev = np.array(rev)
            if not np.array_equal(geo['soft'], geo['soft'][pm]):
                reject.append('material mismatch')
                continue
            if div > 1:
                mid = len(pos) + pm[:, None] * (div - 1) + np.where(rev[:, None], div - 2 - np.arange(div - 1)[None, :], np.arange(div - 1)[None, :])
                perm = np.r_[perm, mid.ravel()]
            out.append(dict(Q=Q, D=D, t=t, perm=perm, max_node_error=float(max(err))))
    assert len(out) >= 1
    for a in out:
        for b in out:
            h = next((h for h in out if la.norm(h['Q'] - a['Q'] @ b['Q']) < 1e-07 and np.array_equal(h['perm'], a['perm'][b['perm']])))
            assert la.norm(h['Q'] - a['Q'] @ b['Q']) < 1e-07
            assert np.array_equal(h['perm'], a['perm'][b['perm']])
    return (out, dict(parent_rotations=len(seen), accepted=len(out), rejected=Counter(reject)))

def project(u, E, ops):
    u = u.reshape(-1, 6).copy()
    u[:, :3] -= u[:, :3].mean(axis=0)
    pu = np.zeros_like(u)
    pe = np.zeros_like(E)
    for op in ops:
        Q = op['Q']
        p = op['perm']
        pu[p, :3] += u[:, :3] @ Q.T
        pu[p, 3:] += np.linalg.det(Q) * (u[:, 3:] @ Q.T)
        pe += Q @ E @ Q.T
    return (u, pu / len(ops), pe / len(ops))

def basis():
    B = np.zeros((6, 3, 3))
    B[:3] = np.array([np.diag(e) for e in np.eye(3)])
    for h, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)], 3):
        B[h, i, j] = B[h, j, i] = 1 / np.sqrt(2)
    return B
