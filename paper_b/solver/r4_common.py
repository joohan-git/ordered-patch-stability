from r3_common import *
from r3_operator import geometry
from scipy.optimize import brentq
from scipy.ndimage import label
from computations.common.bloch_frame import beam_matrix, geometric_matrix
PROTOCOL = read(HERE / 'r4_protocol.json')
PROTOCOL_HASH = hashlib.sha256((HERE / 'r4_protocol.json').read_bytes()).hexdigest()

class BinaryFrame(InclusionFrame):

    def __init__(self, soft, origin, div=2):
        start = time.perf_counter()
        self.soft = np.asarray(soft, dtype=bool)
        self.origin = np.array(origin)
        L = self.L = len(soft)
        self.div = div
        self.name = 'cco'
        self.data = d = data_cco()
        self.A = d['A']
        self.ncells = L ** 3
        self.n0 = len(d['frac'])
        self.m0 = len(d['edges'])
        self.cell_volume = abs(la.det(self.A))
        self.volume = self.ncells * self.cell_volume
        self.cells = cells = np.array(list(np.ndindex(L, L, L)))
        self.center = np.full(3, L / 2)
        self.posfrac, self.dofs, self.delta, self.element_distance, _, self.element_type = geometry(L, div)
        self.pos = self.posfrac @ self.A
        self.ndof = 6 * len(self.pos)
        self.free = np.arange(3, self.ndof)
        self.parents = np.repeat(np.arange(self.ncells * self.m0), div)
        self.owners = np.repeat(np.arange(self.ncells), self.m0 * div)
        mid = self.posfrac[self.dofs[::div, 0] // 6] + self.delta[::div] @ la.inv(self.A) * div / 2
        block = np.floor(mid - self.origin).astype(int) % L
        self.parent_block = block
        self.parent_soft = self.soft[tuple(block.T)]
        self.parent_slender = np.where(self.parent_soft, 0.02, 0.03)
        self.parent_lengths = la.norm(self.delta[::div], axis=1) * div
        radius = self.parent_slender * self.parent_lengths
        self.areas = np.repeat(np.pi * radius ** 2, div)
        dest = cells[:, None, :] + np.array([e[2] for e in d['edges']])[None, :, :]
        self.shifts = np.zeros((self.ncells * self.m0, div, 3), int)
        self.shifts[:, -1] = (dest // L).reshape(-1, 3)
        self.shifts = self.shifts.reshape(-1, 3)
        self.rows = np.repeat(self.dofs, 12, axis=1).ravel()
        self.cols = np.tile(self.dofs, (1, 12)).ravel()
        cache = {}
        ke = []
        ge = []
        for j in range(len(radius)):
            key = (j % self.m0, bool(self.parent_soft[j]))
            dd = self.delta[j * div]
            if key not in cache:
                cache[key] = (beam_matrix(np.zeros(3), dd, radius[j]), geometric_matrix(np.zeros(3), dd))
            k, g = cache[key]
            ke.append(k)
            ge.append(g)
        self.Ke = np.repeat(ke, div, axis=0)
        self.Ge = np.repeat(ge, div, axis=0)
        self.K = self.assemble(self.Ke)
        self.Kf = self.K[self.free, :][:, self.free].tocsc()
        t = time.perf_counter()
        self.factor = LeanFactor(self.Kf, 6 * self.n0 * self.ncells - 3, 6 * (div - 1))
        self.factor_seconds = time.perf_counter() - t
        self.factor_method = 'condensed'
        self.factor_nnz = self.factor.factor.nnz
        self.S = S
        self.basis = BASIS
        self.affine = np.zeros((6, len(self.Ke), 12))
        self.affine[:, :, 6:9] = np.einsum('aij,ej->aei', BASIS, self.delta)
        self.BK = self.cross(self.Ke)
        self.Z = self.factor.solve(self.BK)
        self.MK = np.einsum('aei,eij,bej->ab', self.affine, self.Ke, self.affine)
        self.Ctotal = self.MK - self.BK.T @ self.Z
        self.Ctotal = (self.Ctotal + self.Ctotal.T) / 2
        self.C = self.Ctotal / self.volume
        self.setup_seconds = time.perf_counter() - start

def eigenpair(f, k=None, count=2, tol=2e-11):
    gamma = k is None or la.norm(k) < 1e-12
    K = f.Kf if gamma else f.assemble(f.Ke, k).tocsc()
    H = f.Hf if gamma else f.assemble(f.He, k).tocsc()
    fac = f.factor if gamma else LeanFactor(K, 6 * f.n0 * f.ncells, 6 * (f.div - 1))
    inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=K.dtype)
    vals, V = sla.eigsh(H, k=count, M=K, Minv=inv, which='LA', tol=tol, ncv=28, maxiter=10000, v0=np.random.default_rng(77).normal(size=len(K.indptr) - 1))
    ix = np.argsort(vals)[::-1]
    loads = 1 / vals[ix]
    V = V[:, ix]
    residual = []
    for j, t in enumerate(loads):
        kv = K @ V[:, j]
        hv = H @ V[:, j]
        residual.append(float(la.norm(kv - t * hv) / (la.norm(kv) + abs(t) * la.norm(hv))))
    assert max(residual) < 1e-07, residual
    if gamma:
        u = np.zeros((f.ndof, count))
        u[f.free] = V
    else:
        u = V
    return (loads, u, residual)

def affine9(f):
    old = f.affine
    a = np.zeros((9, len(f.Ke), 12))
    a[:, :, 6:9] = np.einsum('aij,ej->aei', np.eye(9).reshape(9, 3, 3), f.delta)
    f.affine = a
    BK = f.cross(f.Ke)
    BH = f.cross(f.He)
    f.affine = old
    MK = np.einsum('aei,eij,bej->ab', a, f.Ke, a)
    MH = np.einsum('aei,eij,bej->ab', a, f.He, a)
    return (BK, BH, MK, MH)

def directions_all():
    return np.vstack([np.array([t for t in itertools.product([-1, 0, 1], repeat=3) if any(t)], float) / np.linalg.norm(np.array([t for t in itertools.product([-1, 0, 1], repeat=3) if any(t)], float), axis=1)[:, None], directions(64)])
DIRS = directions_all()

def min_acoustic(C, C0, refine=True):

    def val(n):
        n = np.asarray(n) / la.norm(n)
        P = np.kron(np.eye(3), n[:, None])
        return float(la.eigvalsh(P.T @ C @ P, P.T @ C0 @ P, check_finite=False)[0])
    rows = sorted([(val(n), n) for n in DIRS], key=lambda x: x[0])
    best = rows[0]
    if refine:
        for _, n in rows[:3]:
            opt = minimize(val, n, method='Nelder-Mead', options=dict(maxiter=180, xatol=2e-06, fatol=1e-09))
            if opt.fun < best[0]:
                best = (float(opt.fun), opt.x / la.norm(opt.x))
    return dict(value=best[0], direction=best[1])

class SpectralTangent:

    def __init__(self, f):
        self.f = f
        BK, BH, self.MK, self.MH = affine9(f)
        sc = 1 / np.sqrt(f.Kf.diagonal())
        K = f.Kf.toarray() * sc[:, None] * sc[None, :]
        H = f.Hf.toarray() * sc[:, None] * sc[None, :]
        self.mu, V = la.eigh(H, K, check_finite=False)
        V = sc[:, None] * V
        self.B0 = V.T @ BK
        self.B1 = V.T @ BH
        self.gamma = 1 / self.mu[-1]
        self.C0 = self.tangent(0)

    def tangent(self, t):
        B = self.B0 - t * self.B1
        C = (self.MK - t * self.MH - B.T @ (B / (1 - t * self.mu)[:, None])) / self.f.volume
        return (C + C.T) / 2

    def gibbs(self, t):
        return S.T @ (self.tangent(t) + t * self.f.p0 * volume_hessian(3)) @ S

    def roots(self):
        upper = self.gamma * (1 - 1e-07)
        C0 = S.T @ self.C0 @ S

        def pd(t):
            return float(la.eigvalsh(self.gibbs(t), C0)[0])
        pdr = self.gamma if pd(upper) > 0 else brentq(pd, 0, upper, xtol=1e-13 * self.gamma, rtol=1e-12)
        near = min_acoustic(self.tangent(upper), self.C0)
        ler = self.gamma if near['value'] > 0 else brentq(lambda t: min_acoustic(self.tangent(t), self.C0)['value'], 0, upper, xtol=1e-11 * self.gamma, rtol=1e-10)
        return dict(PD=pdr, LE=ler, Gamma=self.gamma, LE_censored=near['value'] > 0, acoustic_at_upper=near)

class IterativeTangent:

    def __init__(self, f):
        self.f = f
        self.BK, self.BH, self.MK, self.MH = affine9(f)
        self.cache = {}
        self.iterations = {}
        self.C0 = self.tangent(0.0)

    def tangent(self, t):
        if t in self.cache:
            return self.cache[t]
        f = self.f
        A = (f.Kf - t * f.Hf).tocsr()
        B = self.BK - t * self.BH
        inv = sla.LinearOperator(A.shape, matvec=f.factor.solve, dtype=float)
        X = np.zeros_like(B)
        counts = []
        for j in range(9):
            it = [0]
            x, info = sla.cg(A, B[:, j], x0=f.factor.solve(B[:, j]), rtol=2e-11, atol=0.0, M=inv, maxiter=6000, callback=lambda x: it.__setitem__(0, it[0] + 1))
            assert info == 0, (t, j, info)
            X[:, j] = x
            counts.append(it[0])
        C = (self.MK - t * self.MH - B.T @ X) / f.volume
        C = (C + C.T) / 2
        self.cache[t] = C
        self.iterations[t] = counts
        return C

    def gibbs(self, t):
        return S.T @ (self.tangent(t) + t * self.f.p0 * volume_hessian(3)) @ S

def pattern(code):
    return np.array([code >> i & 1 for i in range(8)], np.uint8).reshape(2, 2, 2)

def code_of(p):
    return sum((int(x) << i for i, x in enumerate(np.array(p).ravel())))

def canonical(code):
    p = pattern(code)
    return min((code_of(np.roll(p, sh, axis=(0, 1, 2))) for sh in itertools.product(range(2), repeat=3)))

def grid_points(n):
    return [np.array(q) / n for q in itertools.product(range(n), repeat=3) if q <= tuple((-x % n for x in q))]

def mode_stats(f, u, eps=None, k=None):
    ue = u[f.dofs].astype(complex)
    if eps is not None:
        ue += np.einsum('a,aei->ei', eps, f.affine)
    if k is not None:
        ue[:, 6:] *= np.exp(2j * np.pi * (f.shifts @ k))[:, None]
    ke = np.einsum('ei,eij,ej->e', ue.conj(), f.Ke, ue).real
    he = np.einsum('ei,eij,ej->e', ue.conj(), f.He, ue).real
    soft = f.parent_soft[f.parents]
    nnode = len(f.posfrac)
    ns = np.zeros(nnode, int)
    nh = np.zeros(nnode, int)
    for col in [0, 6]:
        np.add.at(ns, f.dofs[soft, col] // 6, 1)
        np.add.at(nh, f.dofs[~soft, col] // 6, 1)
    inter = (ns > 0) & (nh > 0)
    parentend = f.dofs.reshape(-1, f.div, 12)
    interface_parent = inter[parentend[:, 0, 0] // 6] | inter[parentend[:, -1, 6] // 6]
    interface = interface_parent[f.parents]
    n = f.L ** 3
    par = np.arange(n)

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for c in np.argwhere(f.soft):
        i = np.ravel_multi_index(tuple(c), f.soft.shape)
        for axis in range(3):
            d = c.copy()
            d[axis] = (d[axis] + 1) % f.L
            if f.soft[tuple(d)]:
                par[find(i)] = find(np.ravel_multi_index(tuple(d), f.soft.shape))
    roots = np.array([find(i) for i in range(n)])
    bc = np.ravel_multi_index(tuple(f.parent_block.T), f.soft.shape)
    ec = roots[bc][f.parents]
    clusters = []
    for root in np.unique(roots[f.soft.ravel()]):
        blocks = int(np.sum((roots == root) & f.soft.ravel()))
        mask = soft & (ec == root)
        clusters.append(dict(blocks=blocks, K_fraction=float(ke[mask].sum() / ke.sum())))
    clusters.sort(key=lambda x: x['K_fraction'], reverse=True)
    groups = dict(soft=soft, hard=~soft, soft_interior=soft & ~interface, soft_interface=soft & interface, hard_interface=~soft & interface)
    return dict(regions={name: dict(K_fraction=float(ke[m].sum() / ke.sum()), H_fraction=float(he[m].sum() / he.sum()), elements=int(m.sum())) for name, m in groups.items()}, soft_clusters=clusters, largest_cluster_blocks=max([x['blocks'] for x in clusters], default=0), location='soft-interface' if ke[soft & interface].sum() > 0.5 * ke.sum() else 'soft-interior' if ke[soft & ~interface].sum() > 0.5 * ke.sum() else 'distributed', parent_energy_IPR=float(np.sum(np.bincount(f.parents, weights=ke / ke.sum()) ** 2)))

def force_diagnostics(f, u=None, eps=None, k=None):
    fr = crystal(f.div)
    R, _, _ = response_basis(fr)
    ef = np.einsum('b,bel->el', [-1, -1, -1, 0, 0, 0], R)
    dd = np.array([e['b'] - e['a'] for e in fr.elements])
    ar = np.einsum('ei,ei->e', ef[:, 6:9], dd / la.norm(dd, axis=1)[:, None])[f.element_type]
    ai = f.pre['forces'] / f.p0
    ratio = ai / ar
    soft = f.parent_soft[f.parents]
    out = {name: dict(axial_ratio_quantiles=np.quantile(ratio[m], [0, 0.05, 0.5, 0.95, 1]), axial_least_squares_factor=float(np.dot(ai[m], ar[m]) / np.dot(ar[m], ar[m]))) for name, m in [('soft', soft), ('hard', ~soft)] if np.any(m)}
    if u is not None:
        ue = u[f.dofs].astype(complex)
        if eps is not None:
            ue += np.einsum('a,aei->ei', eps, f.affine)
        if k is not None:
            ue[:, 6:] *= np.exp(2j * np.pi * (f.shifts @ k))[:, None]
        hc = -batch_geo(dd, ef)
        hi = np.einsum('ei,eij,ej->e', ue.conj(), f.He, ue).real / f.p0
        hr = np.einsum('ei,eij,ej->e', ue.conj(), hc[f.element_type], ue).real
        out['mode_weighted_soft_H_factor'] = float(hi[soft].sum() / hr[soft].sum())
        out['mode_weighted_all_H_factor'] = float(hi.sum() / hr.sum())
        out['note'] = 'Mode-weighted factors are a posteriori diagnostics only, never used to define references, targets, or pass criteria. Axial reference is the uniform soft crystal under equal applied mean pressure.'
    return out
