from t1_nonlinear_setup import *
import scipy.linalg as la
import scipy.sparse.linalg as sla
from scipy.optimize import minimize, brentq
import traceback, gc, itertools

def c9(m, ke):
    f = m.f
    B = np.zeros((len(f.free), 9))
    M = np.zeros((9, 9))
    basis = np.eye(9).reshape(9, 3, 3)
    aff = np.zeros((9, len(ke), 12))
    aff[:, :, 6:9] = np.einsum('aij,ej->aei', basis, f.delta)
    A = f.assemble(ke)[f.free, :][:, f.free].tocsr()
    fac = rf.LeanFactor(A, 6 * f.n0 * f.ncells - 3, 6 * (f.div - 1))
    for j in range(9):
        B[:, j] = f.scatter(np.einsum('eij,ej->ei', ke, aff[j]))[f.free]
    M = np.einsum('aei,eij,bej->ab', aff, ke, aff, optimize=True)
    X = fac.solve(B)
    C = M - B.T @ X
    er = float(la.norm(A @ X - B) / la.norm(B))
    return (((C + C.T) / 2).reshape(3, 3, 3, 3), er)

def acoustic(C, C0, extra=None):

    def value(n):
        n = n / la.norm(n)
        Q = np.einsum('ijkl,j,l->ik', C, n, n)
        Q0 = np.einsum('ijkl,j,l->ik', C0, n, n)
        return float(la.eigvalsh(Q, Q0)[0])
    ns = [np.array(n, float) for n in itertools.product([-1, 0, 1], repeat=3) if any(n)]
    for i in range(100):
        z = 1 - 2 * (i + 0.5) / 100
        ph = i * np.pi * (3 - np.sqrt(5))
        ns.append(np.array([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z]))
    if extra is not None:
        ns.append(np.array(extra))
    vals = sorted([(value(n), n / la.norm(n)) for n in ns], key=lambda t: t[0])
    opts = []

    def direct(t):
        return np.array([np.sin(t[0]) * np.cos(t[1]), np.sin(t[0]) * np.sin(t[1]), np.cos(t[0])])
    for _, n in vals[:3]:
        opt = minimize(lambda t: value(direct(t)), [np.arccos(n[2]), np.arctan2(n[1], n[0])], method='Nelder-Mead', options=dict(maxiter=400, xatol=1e-08, fatol=1e-12))
        opts.append(dict(value=float(opt.fun), direction=direct(opt.x), success=bool(opt.success)))
    best = min(opts, key=lambda r: r['value'])
    best['sampled_min'] = vals[0][0]
    best['directions'] = len(ns)
    return best
