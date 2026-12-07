import os, sys, json, time, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parent
STAGE = Path(__file__).resolve().parent
RELEASE = Path(os.environ['K08_RELEASE'])
CGD = Path(os.environ.get('RCSR_CGD', 'rcsr.cgd'))
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['RCSR_CGD'] = str(CGD)
os.environ['K08_CACHE'] = str(HERE / 'r2_cache')
os.environ['K08_OUTPUT'] = str(HERE / 'r2_cache')
sys.dont_write_bytecode = True
sys.path.insert(0, str(RELEASE))
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as sla
import gemmi
from scipy.optimize import minimize
from computations.validation.beam_validation import ConsistentFrame, ConsistentAtlas
from computations.atlas.bootstrap import build_graph
from computations.common.rcsr_loader import read_cgd

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)

def dump(p, x):
    Path(p).write_text(json.dumps(x, indent=2, default=plain, allow_nan=False), encoding='utf-8')

def memory():
    import psutil
    x = psutil.Process().memory_info()
    return dict(peak_GiB=getattr(x, 'peak_wset', x.rss) / 2 ** 30)
NETS = None
WEB = Path(os.environ.get('RCSR_CGD', 'rcsr.cgd'))

def read_web():
    out = []
    for block in WEB.read_text(encoding='utf-8').split('start\n')[1:]:
        s = [x.strip() for x in block.strip().splitlines()]
        try:
            name = s[1]
            i = 3
            for _ in range(5):
                i += int(s[i].split()[0]) + 1
            group = s[i].split()[0].replace('(', '').replace(')', '')
            i += 1
            cell = list(map(float, s[i].split()))
            i += 1
            n = int(s[i])
            i += 1
            nodes = []
            for _ in range(n):
                nodes.append((int(s[i].split()[1]), np.array(list(map(float, s[i + 1].split())))))
                i += 6
            n = int(s[i])
            i += 1
            ecs = []
            for _ in range(n):
                ecs.append(np.array(list(map(float, s[i + 1].split()))))
                i += 5
            out.append(dict(name=name, group=group, cell=cell, nodes=nodes, ecs=ecs))
        except (ValueError, IndexError):
            continue
    return out
CAT = {x['name']: x for x in read(RELEASE / 'computations/atlas/catalog.json')['graphs']}

def graph(name):
    global NETS
    if NETS is None:
        NETS = read_web()
    g = build_graph(name, NETS)
    g['release_hash_match'] = g['graph_sha256'] == CAT[name]['graph_sha256']
    return g

def hydrate(g):
    return dict(name=g['name'], frac=np.asarray(g['frac']), A=np.asarray(g['A']), cn=np.asarray(g['cn']), edges=[(i, j, np.asarray(sh, int)) for i, j, sh in g['edges']], sg=gemmi.find_spacegroup_by_name(g['space_group']), lengths=g['lengths'])

def frame(name, div=2):
    g = graph(name)
    f = ConsistentFrame(name, 0.02, div, hydrate(g))
    at = ConsistentAtlas(f)
    return (g, f, at)

def directions(count=8192):
    z = 1 - 2 * (np.arange(count) + 0.5) / count
    ph = np.arange(count) * np.pi * (3 - np.sqrt(5))
    return np.c_[np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z]

def acoustic(C, S, n):
    n = np.asarray(n)
    E = S.T.reshape(6, 3, 3)
    B = np.einsum('aij,...j->...ia', E, n)
    return np.einsum('...ia,ab,...jb->...ij', B, C, B)

def envelope(x):
    return np.where(abs(x) < 1, np.cos(np.pi * np.minimum(abs(x), 1) / 2) ** 2, 0.0)

def bloch_vector(f, k, polarization=None):
    vals, V = f.eigen(k, min(4, f.ndof - 1), vectors=True)
    if polarization is None:
        return (float(vals[0]), V[:, 0])
    use = vals < vals[0] * (1 + 1e-06)
    U = la.orth(V[:, use])
    target = np.zeros(f.ndof, complex)
    target.reshape(-1, 6)[:, :3] = np.asarray(polarization)
    v = U @ (U.conj().T @ target)
    v /= la.norm(v)
    return (float(vals[0]), v)

def rayleigh_product(f, k, v, halfwidths, details=False):
    halfwidths = np.asarray(halfwidths, float)
    ia = la.inv(f.A)
    Ks = []
    Hs = []
    scalar = {}

    def sums(x, y):
        key = tuple(np.round(np.r_[x, y], 10))
        if key in scalar:
            return scalar[key]
        out = np.ones(3)
        for j, h in enumerate(halfwidths):
            ns = np.arange(int(np.floor(-h - max(x[j], y[j]))) - 1, int(np.ceil(h - min(x[j], y[j]))) + 2)
            a = envelope((ns + x[j]) / h)
            b = envelope((ns + y[j]) / h)
            out *= np.array([a @ a, b @ b, a @ b])
        scalar[key] = out
        return out
    for e, G in zip(f.elements, f.Gm):
        va = v[e['di']]
        vb = v[e['dj']] * np.exp(2j * np.pi * np.dot(k, e['shift']))
        sii, sjj, sij = sums(e['a'] @ ia, e['b'] @ ia)

        def ev(M):
            return (sii * np.vdot(va, M[:6, :6] @ va) + sjj * np.vdot(vb, M[6:, 6:] @ vb) + 2 * sij * np.vdot(va, M[:6, 6:] @ vb).real).real
        Ks.append(ev(e['K']))
        Hs.append(ev(-G))
    K = float(np.sum(Ks))
    H = float(np.sum(Hs))
    if H <= 0:
        return np.inf
    t = K / H
    if not details:
        return t
    corners = np.array(list(__import__('itertools').product([-1, 1], repeat=3))) * halfwidths
    return dict(load=t, K=K, H=H, halfwidth_cells=halfwidths, circumscribed_radius=float(np.max(la.norm(corners @ f.A, axis=1))), represented_cells_upper=int(np.prod(2 * np.ceil(halfwidths) + 3)), element_K=Ks, element_H=Hs)

def rayleigh_direct(f, k, v, halfwidths):
    ia = la.inv(f.A)
    h = np.asarray(halfwidths)
    ns = np.array(list(__import__('itertools').product(*[range(-int(np.ceil(a)) - 3, int(np.ceil(a)) + 4) for a in h])))
    K = H = 0.0
    for e, G in zip(f.elements, f.Gm):
        a = e['a'] @ ia
        b = e['b'] @ ia
        wa = np.prod(envelope((ns + a) / h), axis=1)
        wb = np.prod(envelope((ns + b) / h), axis=1)
        v1 = v[e['di']]
        v2 = v[e['dj']] * np.exp(2j * np.pi * np.dot(k, e['shift']))
        U = np.c_[wa[:, None] * v1, wb[:, None] * v2]
        K += np.einsum('ni,ij,nj->', U.conj(), e['K'], U).real
        H -= np.einsum('ni,ij,nj->', U.conj(), G, U).real
    return K / H

def real_rayleigh_product(f, k, v, halfwidths):
    base = rayleigh_product(f, k, v, halfwidths, True)
    ia = la.inv(f.A)
    Kpair = Hpair = 0j
    cache = {}

    def sums(x, y):
        key = tuple(np.round(np.r_[x, y], 10))
        if key in cache:
            return cache[key]
        ans = np.ones(3, complex)
        for j, h in enumerate(halfwidths):
            ns = np.arange(int(np.floor(-h - max(x[j], y[j]))) - 1, int(np.ceil(h - min(x[j], y[j]))) + 2)
            a = envelope((ns + x[j]) / h)
            b = envelope((ns + y[j]) / h)
            z = np.exp(4j * np.pi * k[j] * ns)
            ans *= np.array([z @ (a * a), z @ (b * b), z @ (a * b)])
        cache[key] = ans
        return ans
    for e, G in zip(f.elements, f.Gm):
        a = v[e['di']]
        b = v[e['dj']] * np.exp(2j * np.pi * np.dot(k, e['shift']))
        sii, sjj, sij = sums(e['a'] @ ia, e['b'] @ ia)

        def ev(M):
            return sii * (a @ M[:6, :6] @ a) + sjj * (b @ M[6:, 6:] @ b) + 2 * sij * (a @ M[:6, 6:] @ b)
        Kpair += ev(e['K'])
        Hpair += ev(-G)
    return {name: dict(K=(base['K'] + sign * Kpair.real) / 2, H=(base['H'] + sign * Hpair.real) / 2, load=(base['K'] + sign * Kpair.real) / (base['H'] + sign * Hpair.real)) for name, sign in [('real', 1), ('imag', -1)]}
