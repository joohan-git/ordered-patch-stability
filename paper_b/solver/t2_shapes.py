import itertools
import numpy as np
import scipy.linalg as la
from scipy.special import spherical_jn
from scipy.integrate import quad
from t2_cube import green

def spheroid_matrix(A, R, aspect=2.0):
    z = np.asarray(A[2], float)
    z = z / la.norm(z)
    a = R / aspect ** (1 / 3)
    c = a * aspect
    return a * np.eye(3) + (c - a) * np.outer(z, z)

def volume(H):
    return 4 * np.pi * abs(la.det(H)) / 3

def isolated(C, H, order):
    mu, w = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2 * order) * np.pi / order
    mm, pp = np.meshgrid(mu, phi, indexing='ij')
    u = np.c_[np.sqrt(1 - mm.ravel() ** 2) * np.cos(pp.ravel()), np.sqrt(1 - mm.ravel() ** 2) * np.sin(pp.ravel()), mm.ravel()]
    n = u @ la.inv(H)
    n /= la.norm(n, axis=1)[:, None]
    return green(C, n, np.repeat(w / (4 * order), 2 * order))

def periodic(C, A, L, H, cutoff, Ps, centers=None):
    centers = np.zeros((1, 3)) if centers is None else np.asarray(centers)
    f = len(centers) * volume(H) / (L ** 3 * abs(la.det(A)))
    G = 2 * np.pi * la.inv(L * A).T
    bound = np.ceil(cutoff * la.norm(la.inv(G @ H), axis=0)).astype(int)
    yz = np.array(list(itertools.product(range(-bound[1], bound[1] + 1), range(-bound[2], bound[2] + 1))))
    P = np.zeros((6, 6))
    mass = 0.0
    count = 0
    for i in range(bound[0] + 1):
        h = np.c_[np.full(len(yz), i), yz]
        if i == 0:
            h = h[(h[:, 1] > 0) | (h[:, 1] == 0) & (h[:, 2] > 0)]
        k = h @ G
        q = la.norm(k @ H, axis=1)
        ok = (q > 0) & (q <= cutoff)
        k = k[ok]
        q = q[ok]
        structure = abs(np.exp(-1j * (k @ (centers @ A).T)).mean(axis=1)) ** 2
        w = 2 * f * (3 * spherical_jn(1, q) / q) ** 2 * structure
        P += green(C, k / la.norm(k, axis=1)[:, None], w)
        mass += w.sum()
        count += 2 * len(w)
    tail = 1 - 2 / (3 * np.pi) * quad(lambda q: 9 * spherical_jn(1, q) ** 2, 0, cutoff, epsabs=1e-11, limit=500)[0]
    raw = mass + tail
    P = (P + tail * Ps) * (1 - f) / raw
    return (P, dict(cutoff_ellipsoidal_q=cutoff, wavevectors=count, continuum_tail_mass=tail, raw_Parseval_mass=raw, exact_Parseval_mass=1 - f, Parseval_correction=(1 - f) / raw))

def domain(A, L, shape, Rf=0.34):
    hmin = min(1 / la.norm(la.inv(A), axis=0))
    R = Rf * L * hmin
    if shape == 'two_spheres':
        R = 0.34 * 8 * hmin / 2 ** (1 / 3)
        centers = np.array([[L / 4] * 3, [3 * L / 4] * 3])
        H = R * np.eye(3)
    else:
        cells = np.array(list(np.ndindex(L, L, L)))
        cen = np.full(3, L / 2)
        if la.norm(((cells + 0.5 - cen + L / 2) % L - L / 2) @ A, axis=1).min() > 0.22 * L * hmin:
            cen += 0.5
        centers = cen[None]
        H = spheroid_matrix(A, R) if shape == 'spheroid' else R * np.eye(3)
    return dict(R=R, H=H, centers=centers, fraction=len(centers) * volume(H) / (L ** 3 * abs(la.det(A))))

def nonoverlap(A, L, H, centers):
    bound = np.ceil(2 * la.norm(H @ la.inv(L * A), axis=0) + 1).astype(int)
    shifts = np.array(list(itertools.product(*[range(-a, a + 1) for a in bound])))
    closest = np.inf
    pair = None
    for i, a in enumerate(centers):
        for j, b in enumerate(centers):
            delta = (b - a + L * shifts) @ A @ la.inv(H)
            d = la.norm(delta, axis=1)
            if i == j:
                d[np.all(shifts == 0, axis=1)] = np.inf
            m = int(np.argmin(d))
            if d[m] < closest:
                closest = float(d[m])
                pair = [i, j, shifts[m].tolist()]
    return dict(nonoverlap=closest >= 2 - 1e-12, minimum_scaled_separation=closest, closest_pair=pair)

def periodic_distance(frac, A, L, H, centers, R):
    frac = np.asarray(frac)
    best = np.full(frac.shape[:-1], np.inf)
    reach = la.norm(H @ la.inv(A), axis=0)
    bounds = np.ceil(reach / L + 0.5).astype(int)
    shifts = np.array(list(itertools.product(*[range(-a, a + 1) for a in bounds])))
    for center in centers:
        df = (frac - center + L / 2) % L - L / 2
        for shift in shifts:
            d = la.norm((df + L * shift) @ A @ la.inv(H), axis=-1)
            best = np.minimum(best, d)
    return best * R
