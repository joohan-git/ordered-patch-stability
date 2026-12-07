import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np
from numba import njit
N = 9
SIZE = 1 + N + N * N

@njit(cache=False)
def const(v):
    a = np.zeros(SIZE)
    a[0] = v
    return a

@njit(cache=False)
def variable(v, i):
    a = const(v)
    a[1 + i] = 1
    return a

@njit(cache=False)
def mul(a, b):
    c = np.empty(SIZE)
    c[0] = a[0] * b[0]
    for i in range(N):
        c[1 + i] = a[0] * b[1 + i] + b[0] * a[1 + i]
        for j in range(N):
            h = 1 + N + i * N + j
            c[h] = a[0] * b[h] + b[0] * a[h] + a[1 + i] * b[1 + j] + b[1 + i] * a[1 + j]
    return c

@njit(cache=False)
def unary(a, v, d, dd):
    c = np.empty(SIZE)
    c[0] = v
    for i in range(N):
        c[1 + i] = d * a[1 + i]
        for j in range(N):
            h = 1 + N + i * N + j
            c[h] = d * a[h] + dd * a[1 + i] * a[1 + j]
    return c

@njit(cache=False)
def inv(a):
    x = 1 / a[0]
    return unary(a, x, -x * x, 2 * x * x * x)

@njit(cache=False)
def sqrt(a):
    x = np.sqrt(a[0])
    return unary(a, x, 0.5 / x, -0.25 / (x * x * x))

@njit(cache=False)
def atan2(y, x):
    a = mul(y, inv(x))
    d = 1 / (1 + a[0] * a[0])
    return unary(a, np.arctan2(y[0], x[0]), d, -2 * a[0] * d * d)

@njit(cache=False)
def dot(a, b):
    c = const(0.0)
    for i in range(3):
        c += mul(a[i], b[i])
    return c

@njit(cache=False)
def cross(a, b):
    c = np.empty((3, SIZE))
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        c[i] = mul(a[j], b[k]) - mul(a[k], b[j])
    return c

@njit(cache=False)
def scale(a, b):
    c = np.empty((3, SIZE))
    for i in range(3):
        c[i] = mul(a[i], b)
    return c

@njit(cache=False)
def rotation(a):
    z = dot(a, a)
    if z[0] < 0.25:
        c1 = const(1 / 6227020800.0)
        c2 = const(1 / 87178291200.0)
        for a1, a2 in ((-1 / 39916800.0, -1 / 479001600.0), (1 / 362880.0, 1 / 3628800.0), (-1 / 5040.0, -1 / 40320.0), (1 / 120.0, 1 / 720.0), (-1 / 6.0, -1 / 24.0), (1.0, 0.5)):
            c1 = mul(c1, z) + const(a1)
            c2 = mul(c2, z) + const(a2)
    else:
        t = sqrt(z)
        si = unary(t, np.sin(t[0]), np.cos(t[0]), -np.sin(t[0]))
        co = unary(t, np.cos(t[0]), -np.sin(t[0]), -np.cos(t[0]))
        c1 = mul(si, inv(t))
        c2 = mul(const(1.0) - co, inv(z))
    R = np.empty((3, 3, SIZE))
    for j in range(3):
        e = np.zeros((3, SIZE))
        e[j, 0] = 1
        ax = cross(a, e)
        col = e + scale(ax, c1) + scale(cross(a, ax), c2)
        for i in range(3):
            R[i, j] = col[i]
    return R

@njit(cache=False)
def transpose_matvec(R, v):
    out = np.empty((3, SIZE))
    for j in range(3):
        out[j] = dot(R[:, j], v)
    return out

@njit(cache=False)
def energy_jet(q, L, EA, EI, points, weights):
    d = np.empty((3, SIZE))
    a = np.empty_like(d)
    b = np.empty_like(d)
    for i in range(3):
        d[i] = variable(q[i] + (L if i == 0 else 0.0), i)
        a[i] = variable(q[i + 3], i + 3)
        b[i] = variable(q[i + 6], i + 6)
    length = sqrt(dot(d, d))
    Ra = rotation(a)
    Rb = rotation(b)
    sx = transpose_matvec(Ra, Rb[:, 0])
    sy = transpose_matvec(Ra, Rb[:, 1])
    e = np.zeros((3, SIZE))
    e[0, 0] = 1.0
    v = cross(e, sx)
    end = sy - cross(v, sy) + scale(cross(v, cross(v, sy)), inv(const(1) + sx[0]))
    twist = atan2(end[2], end[1])
    ta = scale(Ra[:, 0], length / L)
    tb = scale(Rb[:, 0], length / L)
    energy = const(0.0)
    for g in range(len(points)):
        t = points[g]
        slope = 6 * t * (1 - t) * d / L + (3 * t * t - 4 * t + 1) * ta + (3 * t * t - 2 * t) * tb
        second = ((6 - 12 * t) * d / L + (6 * t - 4) * ta + (6 * t - 2) * tb) / L
        stretch = sqrt(dot(slope, slope))
        tangent = scale(slope, inv(stretch))
        prime = scale(second - scale(tangent, dot(tangent, second)), inv(stretch))
        s = transpose_matvec(Ra, tangent)
        sp = transpose_matvec(Ra, prime)
        kx = twist / L + mul(mul(s[2], sp[1]) - mul(s[1], sp[2]), inv(const(1.0) + s[0]))
        strain = stretch - const(1.0)
        energy += 0.5 * L * weights[g] * (EA * mul(strain, strain) + EI * (dot(prime, prime) + mul(kx, kx) / 1.3))
    return energy

@njit(cache=False)
def batch_energy(q, length, EA, EI, maps, points, weights):
    ne = len(q)
    en = np.zeros(ne)
    force = np.empty((ne, 12))
    tangent = np.empty((ne, 12, 12))
    for h in range(ne):
        z = energy_jet(q[h], length[h], EA[h], EI[h], points, weights)
        en[h] = z[0]
        force[h] = maps[h].T @ z[1:10]
        tangent[h] = maps[h].T @ z[10:].reshape(9, 9) @ maps[h]
    return (en, force, tangent)

def element_maps(delta):
    maps = []
    for d in delta:
        x = d / np.linalg.norm(d)
        ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y = np.cross(ref, x)
        y /= np.linalg.norm(y)
        R = np.array([x, y, np.cross(x, y)])
        M = np.zeros((9, 12))
        M[:3, :3] = -R
        M[:3, 6:9] = R
        M[3:6, 3:6] = R
        M[6:9, 9:12] = R
        maps.append(M)
    return np.array(maps)

def quadrature(n=6):
    x, w = np.polynomial.legendre.leggauss(n)
    return ((x + 1) / 2, w / 2)
