from wp_common import *
f, p_h = frame('ncj')
Ainv = la.inv(f.A)
out = {}
Z = np.array([0, 0, 0.5])
P = lambda k, c=1: f.eigen(k, c) / p_h
print('Z', P(Z, 4))
B = 2 * np.pi * Ainv
for name, d in [('a*', [1, 0, 0]), ('b*', [0, 1, 0]), ('c*', [0, 0, 1])]:
    d = np.array(d, float)
    row = []
    for t in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
        kc = la.norm(B @ (t * d))
        v = P(Z + t * d, 2)
        row.append((t, float(kc), v.tolist(), float((v[0] - 1.2410450843) / kc ** 2)))
    out[name] = row
    print(name, [(t, round(kc, 4), np.round(v, 4).tolist(), round(c, 2)) for t, kc, v, c in row])
h = 0.02
Binv = la.inv(B)
g = lambda kc: P(Z + Binv @ kc)[0]
H3 = np.zeros((3, 3))
E = np.eye(3) * h
P0 = g(np.zeros(3))
for i in range(3):
    for j in range(3):
        H3[i, j] = (g(E[i] + E[j]) + g(-E[i] - E[j]) - g(E[i] - E[j]) - g(-E[i] + E[j])) / (4 * h * h) if i != j else (g(E[i]) + g(-E[i]) - 2 * P0) / h ** 2
M = H3 / 2
ev = la.eigvalsh(M)
print('curvature tensor M=(1/2)d2P/dk2 eigenvalues (p_h l^2):', ev)
out['M_eigs'] = ev.tolist()
out['kappa_upper'] = float(np.pi ** 2 * ev.sum() / 3)
print('kappa <= pi^2 tr M/3 =', out['kappa_upper'], ' -> 1.241+kappa/R^2 at R=10:', 1.241 + out['kappa_upper'] / 100, '; R for 2.27:', np.sqrt(out['kappa_upper'] / 1.026))
json.dump(out, open(HERE / 'a8_zpoint.json', 'w'), indent=1)
