import gc
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import psutil
from pypardiso import PyPardisoSolver

class Factor:

    def __init__(self, A):
        self.solver = None
        self.n = A.shape[0]
        self.complex = np.iscomplexobj(A.data)
        defect = sla.norm(A - A.T.conj()) / max(sla.norm(A), 1e-30)
        assert defect < 1e-12, ('Hermitian defect', defect)
        H = (A + A.T.conj()) * 0.5
        if self.complex:
            H = sp.bmat([[H.real, -H.imag], [H.imag, H.real]], format='csr')
        self.A = sp.triu(H, format='csr')
        self.A.eliminate_zeros()
        self.A.sort_indices()
        del H
        gc.collect()
        self.solver = PyPardisoSolver(mtype=-2)
        self.solver.set_phase(11)
        self.solver._call_pardiso(self.A, np.zeros(self.A.shape[0]))
        ip = self.solver.iparm
        estimated_bytes = 1024 * max(int(ip[14]), int(ip[15]) + int(ip[16]))
        current = psutil.Process().memory_info().rss
        if current + estimated_bytes + 400000000 > 5800000000:
            self.close()
            raise MemoryError(('PARDISO factor estimate exceeds guarded budget', current, estimated_bytes))
        self.solver.set_phase(22)
        self.solver._call_pardiso(self.A, np.zeros(self.A.shape[0]))
        pos, neg, perturbed = (int(ip[21]), int(ip[22]), int(ip[13]))
        assert perturbed == 0, ('perturbed pivots cannot certify inertia', perturbed)
        assert pos + neg == self.A.shape[0], (pos, neg, self.A.shape)
        if self.complex:
            assert pos % 2 == 0 and neg % 2 == 0, (pos, neg)
            pos //= 2
            neg //= 2
        self.negative = neg
        self.positive = pos
        self.estimate = estimated_bytes
        self.solver.set_phase(33)

    def solve(self, b):
        if self.complex:
            rhs = np.r_[b.real, b.imag]
            x = self.solver._call_pardiso(self.A, np.ascontiguousarray(rhs, dtype=float))
            return x[:self.n] + 1j * x[self.n:]
        return self.solver._call_pardiso(self.A, np.ascontiguousarray(b, dtype=float))

    def close(self):
        if self.solver is not None:
            self.solver.free_memory(everything=True)
            self.solver = None

    def __del__(self):
        self.close()

def spectrum(A, A0, vectors=False):
    fac = Factor(A)
    try:
        neg = fac.negative
        inv = sla.LinearOperator(A.shape, matvec=fac.solve, dtype=A.dtype)
        rng = np.random.default_rng(20261202)
        v0 = rng.normal(size=A.shape[0])
        if np.iscomplexobj(A.data):
            v0 = v0 + 1j * rng.normal(size=A.shape[0])
        ev, V = sla.eigsh(A, k=min(8, max(2, neg + 1)), M=A0, sigma=0.0, OPinv=inv, which='LM', tol=2e-10, maxiter=1000, v0=v0)
        ix = np.argsort(ev)
        ev, V = (ev[ix], V[:, ix])
        er = [float(np.linalg.norm(A @ v - e * (A0 @ v)) / np.linalg.norm(A0 @ v)) for e, v in zip(ev, V.T)]
        result = dict(eta=ev, residual=er, negative_inertia=neg, all_negative_captured=int(np.count_nonzero(ev < 0)) == neg, factor_backend='PARDISO real symmetric embedding')
    finally:
        fac.close()
    result['lowest_certified'] = result['all_negative_captured']
    first = V[:, 0]
    if not result['lowest_certified']:
        factor = Factor(A0)
        try:
            inv = sla.LinearOperator(A0.shape, matvec=factor.solve, dtype=A0.dtype)
            rng = np.random.default_rng(20261202)
            v0 = rng.normal(size=A0.shape[0])
            if np.iscomplexobj(A.data):
                v0 = v0 + 1j * rng.normal(size=A0.shape[0])
            lam, U = sla.eigsh(A0 - A, k=3, M=A0, Minv=inv, which='LA', tol=3e-10, maxiter=3000, ncv=28, v0=v0)
            eta = 1 - lam
            ix = np.argsort(eta)
            eta, U = (eta[ix], U[:, ix])
            er = [float(np.linalg.norm(A @ v - e * (A0 @ v)) / np.linalg.norm(A0 @ v)) for e, v in zip(eta, U.T)]
            if max(er) > 1e-07:
                raise RuntimeError(f'Lowest Bloch eigen residual {er}')
            result.update(eta=eta, residual=er, lowest_certified=True, method='K0-minus-tangent largest generalized eigenpairs', all_negative_captured=int(sum(eta < 0)) == neg)
            first = U[:, 0]
        finally:
            factor.close()
    return (result, first) if vectors else result

def install(ns):
    ns.sc.spectrum = spectrum
