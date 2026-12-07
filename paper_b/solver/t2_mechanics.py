from t2_environment import *
import t2_cube as cube
import t2_group as group
from scipy.spatial import cKDTree
from t2_domain import ball
from r7_heldout import centre_radius
import t2_shapes as shapes

def periodic_coordinates(x, L):
    q = np.remainder(x, L)
    return np.where(q >= L - 1e-12, 0.0, q)

def geometry(g, c):
    geo = group.geometry(g, c['L'], c['div'])
    geo['axes'] = cube.axes_for(geo['A'])
    spec = shapes.domain(geo['A'], c['L'], c['shape'], c.get('Rf', 0.34))
    geo.update(spec)
    geo['centers'] = spec['centers']
    geo['cen'] = spec['centers'].mean(axis=0)
    geo['soft'] = shapes.periodic_distance(geo['pos'][geo['pi']] + geo['delta'] / 2, geo['A'], c['L'], spec['H'], spec['centers'], spec['R']) <= spec['R']
    extra = (geo['pos'][geo['pi'], None, :] + geo['delta'][:, None, :] * np.arange(1, c['div'])[None, :, None] / c['div']).reshape(-1, 3)
    geo['all_pos'] = np.vstack([geo['pos'], extra])
    return geo

class DomainFrame(C.IC.InclusionFrame):

    def __init__(self, *args, **kw):
        self._shape = kw.pop('shape')
        self._distance_calls = 0
        super().__init__(*args, **kw)

    def distance(self, frac):
        self._distance_calls += 1
        df = (np.asarray(frac) - self.center + self.L / 2) % self.L - self.L / 2
        if self._distance_calls == 1:
            return la.norm(df @ self.A, axis=-1)
        spec = shapes.domain(self.A, self.L, self._shape)
        self.center = spec['centers'].mean(axis=0)
        return shapes.periodic_distance(frac, self.A, self.L, spec['H'], spec['centers'], self.R)

def build(c):
    g, d = graph_data(c['net'])
    C.SF.graph_data = lambda name: d
    spec = shapes.domain(np.asarray(d['A']), c['L'], c['shape'], c['Rf'])
    assert shapes.nonoverlap(np.asarray(d['A']), c['L'], spec['H'], spec['centers'])['nonoverlap']
    rf = spec['R'] / (c['L'] * min(1 / la.norm(la.inv(np.asarray(d['A'])), axis=0)))
    f = DomainFrame(c['net'], c['L'], rf, c['rin'], c['rout'], c['div'], shape=c['shape'])
    geo = geometry(g, c)
    assert np.array_equal(f.parent_slender == c['rin'], geo['soft'])
    assert la.norm((f.center - geo['cen']) @ f.A) < 1e-10
    f.preload('pressure')
    return f

def embed_patch(V, positions, geo, center_index=0):
    shift = np.floor(geo['centers'][center_index]) @ geo['A']
    frac = (positions + shift) @ la.inv(geo['A'])
    tree = cKDTree(periodic_coordinates(geo['all_pos'], geo['L']), boxsize=geo['L'])
    err, ix = tree.query(periodic_coordinates(frac, geo['L']))
    assert max(err) < 1e-07 and len(set(ix)) == len(ix)
    U = np.zeros((len(geo['all_pos']), 6, V.shape[1]), dtype=V.dtype)
    U[ix] = V.reshape(-1, 6, V.shape[1])
    return U.reshape(-1, V.shape[1])

def embed_crystal(fc, V, k, geo):
    cells = geo['cells']
    n0 = geo['n0']
    nc = len(cells)
    n = len(fc.frac)
    pos = (cells[:, None, :] + fc.frac[None, :, :]).reshape(-1, 3)
    vec = (np.exp(2j * np.pi * (cells @ k))[:, None, None, None] * V.reshape(1, n, 6, -1)).reshape(nc * n, 6, -1)
    tree = cKDTree(periodic_coordinates(geo['all_pos'], geo['L']), boxsize=geo['L'])
    err, ix = tree.query(periodic_coordinates(pos, geo['L']))
    assert max(err) < 1e-07 and len(set(ix)) == len(ix)
    U = np.zeros((len(pos), 6, V.shape[1]), complex)
    U[ix] = vec
    return U.reshape(-1, V.shape[1])

def sector(U, E, ops, N):
    vectors = []
    projected = []
    for j in range(E.shape[0]):
        if U is None:
            a = E[j].ravel()
            p = sum((op['Q'] @ E[j] @ op['Q'].T for op in ops)) / len(ops)
            b = p.ravel()
        else:
            u, pu, pe = group.project(U[:, j], E[j], ops)
            a = np.r_[u.ravel(), np.sqrt(N) * E[j].ravel()]
            b = np.r_[pu.ravel(), np.sqrt(N) * pe.ravel()]
        vectors.append(a)
        projected.append(b)
    X = np.column_stack(vectors)
    Y = np.column_stack(projected)
    q, r = la.qr(X, mode='economic')
    rank = int(np.sum(abs(np.diag(r)) > 1e-10 * la.norm(r)))
    if rank < X.shape[1]:
        return {'sector': 'unresolved', 'reason': 'zero or dependent projected macro mode', 'rank': rank}
    y = la.solve_triangular(r.T, Y.T, lower=True).T
    M = q.conj().T @ y
    M = (M + M.conj().T) / 2
    ev = la.eigvalsh(M).real
    defect = float(la.norm(y - q @ M) / max(la.norm(y), 1e-30)) if la.norm(y) > 1e-12 else 0.0
    if np.all(ev > 1 - 1e-08):
        kind = 'invariant'
    elif np.all(ev < 1e-08):
        kind = 'symmetry-breaking'
    else:
        kind = 'mixed' if np.all((ev < 1e-08) | (ev > 1 - 1e-08)) else 'unresolved'
    return {'sector': kind, 'projector_eigenvalues': ev, 'critical_dimension': len(ev), 'subspace_closure_defect': defect, 'prediction': 'smooth crossover' if kind == 'invariant' else 'bifurcation within 2%' if kind == 'symmetry-breaking' else 'unresolved'}

def clamped(fc, force, R, center, T, c):
    ef = np.einsum('b,bel->el', C.S.T @ np.asarray(T).ravel(), force)
    fc.Gm = list(C.batch_geo(np.array([e['b'] - e['a'] for e in fc.elements]), ef))
    os.environ['R2_MAXDOF'] = '1500000'
    Hshape = shapes.spheroid_matrix(fc.A, R) if c['shape'] == 'spheroid' else R * np.eye(3)
    K, H, nj, pos = ball(fc, R, center, 'nodes', 'sphere', cube.axes_for(fc.A), Hshape)
    if K.shape[0] < 10:
        raise ValueError('empty clamped domain')
    fac = sla.splu(K.tocsc())
    inv = sla.LinearOperator(K.shape, matvec=fac.solve, dtype=float)
    kwargs = dict(M=K, Minv=inv, which='LA', tol=2e-11, maxiter=8000, ncv=28)
    val, V = sla.eigsh(H, k=1, **kwargs, v0=np.random.default_rng(20261207).normal(size=len(pos) * 6))
    load = float(1 / val[0])
    kv = K @ V[:, 0]
    hv = H @ V[:, 0]
    res = float(la.norm(kv - load * hv) / (la.norm(kv) + load * la.norm(hv)))
    assert res < 1e-07
    for count in [8, 16]:
        val, V = sla.eigsh(H, k=min(count, K.shape[0] - 2), **kwargs, v0=np.random.default_rng(20261207).normal(size=K.shape[0]))
        ix = np.argsort(val)[::-1]
        loads = 1 / val[ix]
        V = V[:, ix]
        assert abs(loads[0] / load - 1) < 1e-06
        use = np.abs(loads / load - 1) <= 1e-06
        if not use[-1]:
            break
    return ({'load': load, 'residual': res, 'ndof': K.shape[0], 'loads': loads, 'cluster_resolved': not bool(use[-1])}, V[:, use], pos)
