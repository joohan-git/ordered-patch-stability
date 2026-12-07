from r3_common import *
from pypardiso import PyPardisoSolver
import ctypes
_control = None

def set_threads(n):
    global _control
    if _control is None:
        _control = PyPardisoSolver()
    fn = _control.libmkl.MKL_Set_Num_Threads_Local
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    previous = fn(int(n))
    get = _control.libmkl.MKL_Get_Max_Threads
    get.argtypes = []
    get.restype = ctypes.c_int
    assert get() == n, (n, get())
    return previous

class HermitianFactor:

    def __init__(self, K):
        assert K.shape[0] == K.shape[1]
        complex_ = np.iscomplexobj(K.data)
        err = sp.linalg.norm(K - K.T.conj()) / sp.linalg.norm(K)
        assert err < 1e-12, err
        self.A = sp.triu((K + K.T.conj()) * 0.5, format='csr')
        self.A.sort_indices()
        if complex_:
            self.A.setdiag(self.A.diagonal().real)
            self.A.sort_indices()
        self.solver = PyPardisoSolver(mtype=4 if complex_ else 2)
        self.solver.set_phase(12)
        self.solver._call_pardiso(self.A, np.zeros(self.A.shape[0], dtype=self.A.dtype))
        self.nnz = int(self.solver.iparm[17])
        self.solver.set_phase(33)

    def solve(self, b):
        if not np.iscomplexobj(self.A.data) and np.iscomplexobj(b):
            return self.solve(b.real) + 1j * self.solve(b.imag)
        b = np.asfortranarray(b, dtype=self.A.dtype)
        return self.solver._call_pardiso(self.A, b)

    def __del__(self):
        if hasattr(self, 'solver'):
            try:
                self.solver.free_memory(everything=True)
            except Exception:
                pass

class PardisoCondensed(CondensedFactor):

    def __init__(self, K, njoint, block):
        self.njoint = njoint
        self.block = block
        self.direct = None
        self.B = K[:njoint, njoint:].tocsr()
        D = K[njoint:, njoint:].tocoo()
        nblock = (K.shape[0] - njoint) // block
        assert np.all(D.row // block == D.col // block)
        blocks = np.zeros((nblock, block, block), dtype=K.dtype)
        blocks[D.row // block, D.row % block, D.col % block] = D.data
        self.Dinv = np.linalg.inv(blocks)
        self.internal_nnz = self.Dinv.size
        rows = (np.arange(nblock)[:, None, None] * block + np.arange(block)[None, :, None] + np.zeros((1, 1, block), int)).ravel()
        cols = (np.arange(nblock)[:, None, None] * block + np.arange(block)[None, None, :] + np.zeros((1, block, 1), int)).ravel()
        Di = sp.coo_matrix((self.Dinv.ravel(), (rows, cols)), shape=D.shape).tocsr()
        Di.eliminate_zeros()
        Schur = (K[:njoint, :njoint] - self.B @ Di @ self.B.T.conj()).tocsr()
        Schur.eliminate_zeros()
        self.factor = HermitianFactor(Schur)
        self.L = SimpleNamespace(nnz=self.factor.nnz)
        self.U = SimpleNamespace(nnz=0)
if __name__ == '__main__':
    from r4_common import BinaryFrame, eigenpair
    f = BinaryFrame(np.random.default_rng(20261205).random((2, 2, 2)) < 0.25, [0.2, 0.3, 0.4])
    f.preload('pressure')
    rows = []
    for k in [None, [0.5, 0, 0.5], [0.173, -0.219, 0.334]]:
        K = f.Kf if k is None else f.assemble(f.Ke, k).tocsc()
        nj = 6 * f.n0 * f.ncells - (3 if k is None else 0)
        a = LeanFactor(K, nj, 6)
        b = PardisoCondensed(K, nj, 6)
        rhs = np.random.default_rng(9).normal(size=(K.shape[0], 3))
        if np.iscomplexobj(K.data):
            rhs = rhs + 1j * np.random.default_rng(10).normal(size=rhs.shape)
        xa = a.solve(rhs)
        xb = b.solve(rhs)
        rel = la.norm(xa - xb) / la.norm(xa)
        res = la.norm(K @ xb - rhs) / la.norm(rhs)
        assert rel < 1e-08 and res < 1e-08, (rel, res)
        rows.append(dict(k=k, relative_solution_difference=rel, residual=res, pardiso_nnz=b.factor.nnz, superlu_nnz=a.factor.nnz))
        del a, b
        gc.collect()
    dump(HERE / 'r5_pardiso_verification.json', dict(rows=rows, peak=memory()))
    print(rows, flush=True)
