import os
for _k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[_k] = '1'
import itertools
import numpy as np
import scipy.linalg as la
from numpy.polynomial.legendre import leggauss
S = np.zeros((9, 6))
for i in range(3):
    S[3 * i + i, i] = 1
for a, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)], 3):
    S[3 * i + j, a] = S[3 * j + i, a] = 1 / np.sqrt(2)

def axes_for(A):
    x = A[0] / la.norm(A[0])
    y = A[1] - np.dot(A[1], x) * x
    y /= la.norm(y)
    return np.array([x, y, np.cross(x, y)])

def side_for(R):
    return (4 * np.pi / 3) ** (1 / 3) * R

def inside(x, center, side, axes, strict=False):
    d = np.max(abs((np.asarray(x) - center) @ np.asarray(axes).T), axis=-1)
    return d < side / 2 if strict else d <= side / 2

def fourier(k, side, axes):
    return np.prod(np.sinc(np.asarray(k) @ np.asarray(axes).T * side / (2 * np.pi)), axis=-1)

def green(C, n, w):
    P = np.zeros((6, 6))
    E = S.T.reshape(6, 3, 3)
    for j in range(0, len(n), 4096):
        z = n[j:j + 4096]
        ww = w[j:j + 4096]
        B = np.einsum('aij,nj->nia', E, z)
        Q = np.einsum('nia,ab,njb->nij', B, C, B)
        P += np.einsum('nia,nib,n->ab', B, np.linalg.solve(Q, B), ww)
    return (P + P.T) / 2

def isolated(C, axes=np.eye(3), order=32):
    x, w = leggauss(order)
    x = (x + 1) / 2
    w = w / 2
    tt, zz = np.meshgrid(x, x, indexing='ij')
    ww = (w[:, None] * w[None, :]).ravel()
    tt = tt.ravel()
    zz = zz.ravel()
    bound = 1 / (1 + tt)
    P = np.zeros((6, 6))
    mass = 0.0
    for upper in [False, True]:
        u = bound + (1 - bound) * zz if upper else bound * zz
        jac = 1 - bound if upper else bound
        density = ((3 - tt) / 12 - np.maximum(u * (1 + tt) - 1, 0) ** 3 / (24 * u ** 3 * tt ** 2)) / np.pi ** 2
        wt = 2 * ww * jac * density
        n = np.c_[np.ones(len(u)), u, u * tt]
        n /= la.norm(n, axis=1)[:, None]
        for perm in itertools.permutations(range(3)):
            for sy, sz in itertools.product([-1, 1], repeat=2):
                z = n[:, perm] * [1, sy, sz]
                P += green(C, z @ axes, wt)
                mass += wt.sum()
    return (P, {'order': order, 'raw_Parseval_mass': float(mass)})

def periodic(C, A, L, side, axes, cutoff):
    f = side ** 3 / (L ** 3 * abs(la.det(A)))
    G = 2 * np.pi * la.inv(L * A).T
    bound = np.ceil(2 * cutoff / side * L * la.norm(A, axis=1) / (2 * np.pi)).astype(int)
    yz = np.array(list(itertools.product(range(-bound[1], bound[1] + 1), range(-bound[2], bound[2] + 1))))
    P = np.zeros((6, 6))
    mass = 0.0
    count = 0
    for i in range(bound[0] + 1):
        h = np.c_[np.full(len(yz), i), yz]
        if i == 0:
            h = h[(h[:, 1] > 0) | (h[:, 1] == 0) & (h[:, 2] > 0)]
        k = h @ G
        norm = la.norm(k, axis=1)
        ok = (norm * side / 2 <= cutoff) & (norm > 0)
        k = k[ok]
        norm = norm[ok]
        w = 2 * f * fourier(k, side, axes) ** 2
        P += green(C, k / norm[:, None], w)
        mass += w.sum()
        count += 2 * len(w)
    remainder = 1 - f - mass
    if remainder < -1e-10:
        raise ValueError(('overlapping domain or Fourier mass error', f, mass))
    P += max(0, remainder) * green(C, np.asarray(axes), np.ones(3) / 3)
    return (P, {'cutoff_k_halfside': cutoff, 'wavevectors': count, 'raw_Parseval_mass': float(mass), 'exact_Parseval_mass': float(1 - f), 'face_tail_mass': float(remainder)})

def transfer(Cp, Cm, P, f):
    D = Cp - Cm
    E = la.solve(np.eye(6) + (P + f * la.inv(Cm)) @ D, la.solve(Cm, [-1.0, -1.0, -1.0, 0, 0, 0]))
    sig = (S @ (Cp @ E)).reshape(3, 3)
    s = -np.trace(sig) / 3
    return dict(s=float(s), T=sig / s, sigma=sig, strain=E, concentration_condition=float(np.linalg.cond(np.eye(6) + (P + f * la.inv(Cm)) @ D)))
