from r7_common import *
from scipy.special import spherical_jn
from scipy.integrate import quad

def sphere_P(Cm, order):
    mu, w = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2 * order) * np.pi / order
    mm, pp = np.meshgrid(mu, phi, indexing='ij')
    n = np.c_[np.sqrt(1 - mm.ravel() ** 2) * np.cos(pp.ravel()), np.sqrt(1 - mm.ravel() ** 2) * np.sin(pp.ravel()), mm.ravel()]
    weight = np.repeat(w / (4 * order), 2 * order)
    return green_sum(Cm, n, weight)

def green_sum(Cm, n, weight):
    P = np.zeros((6, 6))
    E = S.T.reshape(6, 3, 3)
    for j in range(0, len(n), 8192):
        z = n[j:j + 8192]
        w = weight[j:j + 8192]
        B = np.einsum('aij,nj->nia', E, z)
        Q = np.einsum('nia,ab,njb->nij', B, Cm, B)
        P += np.einsum('nia,nib,n->ab', B, np.linalg.solve(Q, B), w)
    return (P + P.T) / 2

def periodic_P(Cm, A, L, R, Qmax, Ps):
    f = 4 * np.pi * R ** 3 / (3 * L ** 3 * abs(la.det(A)))
    G = 2 * np.pi * la.inv(L * A).T
    bound = np.ceil(Qmax / R * L * la.norm(A, axis=1) / (2 * np.pi)).astype(int)
    yz = np.array(list(itertools.product(range(-bound[1], bound[1] + 1), range(-bound[2], bound[2] + 1))))
    P = np.zeros((6, 6))
    mass = 0.0
    count = 0
    for i in range(bound[0] + 1):
        h = np.c_[np.full(len(yz), i), yz]
        if i == 0:
            h = h[(h[:, 1] > 0) | (h[:, 1] == 0) & (h[:, 2] > 0)]
        k = h @ G
        x = la.norm(k, axis=1) * R
        sel = (x <= Qmax) & (x > 0)
        k = k[sel]
        x = x[sel]
        w = 2 * f * (3 * spherical_jn(1, x) / x) ** 2
        P += green_sum(Cm, k / la.norm(k, axis=1)[:, None], w)
        mass += w.sum()
        count += 2 * len(x)
    tail = 1 - 2 / (3 * np.pi) * quad(lambda x: 9 * spherical_jn(1, x) ** 2, 0, Qmax, epsabs=1e-11, limit=500)[0]
    rawmass = mass + tail
    P = (P + tail * Ps) * (1 - f) / rawmass
    return (P, dict(cutoff_kR=Qmax, wavevectors=count, continuum_tail_mass=tail, raw_Parseval_mass=rawmass, exact_Parseval_mass=1 - f, Parseval_correction=(1 - f) / rawmass))

def transfer(Cp, Cm, P, f):
    D = Cp - Cm
    E = la.solve(np.eye(6) + (P + f * la.inv(Cm)) @ D, la.solve(Cm, [-1.0, -1.0, -1.0, 0, 0, 0]))
    sig = (S @ (Cp @ E)).reshape(3, 3)
    s = -np.trace(sig) / 3
    return dict(s=float(s), T=sig / s, sigma=sig, strain=E, concentration_condition=float(np.linalg.cond(np.eye(6) + (P + f * la.inv(Cm)) @ D)))

def models(Cp, Cm, A, L, R, cutoffs=(24, 40, 64), order=256):
    start = time.perf_counter()
    f = 4 * np.pi * R ** 3 / (3 * L ** 3 * abs(la.det(A)))
    Ps = sphere_P(Cm, order)
    old = transfer(Cp, Cm, (1 - f) * Ps, f)
    rows = []
    for Q in cutoffs:
        P, info = periodic_P(Cm, A, L, R, Q, Ps)
        h = transfer(Cp, Cm, P, f)
        rows.append(dict(**info, **h, P=P))
    return dict(fraction=f, mean_field=old, periodic=rows)

def development():
    set_threads(4)
    protocol = dict(stage='development on existing r7 data only; no new composite solves', cases=[0, 1, 2, 3, 4], candidates=['r7 sphere plus mean-stress conversion', 'periodic constant-polarization sphere Hill tensor with continuum tail and Parseval normalization'], cutoffs=[24, 40, 64], angular_order=256, selection='Compare transfer tensors, not new-net onsets; freeze final predictor before new nets', interpretation='Periodic Hill is a Galerkin approximation, not an exact solution of the heterogeneous continuum or beam composite')
    freeze(HERE / 'r9_hill_development_protocol.json', protocol)
    rows = []
    for i in protocol['cases']:
        p = read(HERE / f'r7_prediction_heldout_{i}.json')
        m = read(HERE / f'r7_measured_preload_heldout_{i}.json')['calibration']['primary']
        g, d = graph_setup(p['net'], p['graph'])
        out = models(np.array(p['Cp']), np.array(p['Cm']), np.array(d['A']), p['L'], p['R'])
        for h in [out['mean_field'], *out['periodic']]:
            h.update(s_relative_error=h['s'] / m['s'] - 1, tensor_relative_error=la.norm(h['sigma'] - m['sigma']) / la.norm(m['sigma']), path_relative_error=la.norm(h['T'] - m['T']) / la.norm(m['T']))
        rows.append(dict(index=i, net=p['net'], L=p['L'], R=p['R'], measured=m, **out))
        dump(HERE / 'r9_hill_development.json', rows)
        print(i, p['net'], 'old', out['mean_field']['s_relative_error'], out['mean_field']['path_relative_error'], 'periodic', [(h['cutoff_kR'], h['s_relative_error'], h['path_relative_error']) for h in out['periodic']], flush=True)
if __name__ == '__main__':
    development()
