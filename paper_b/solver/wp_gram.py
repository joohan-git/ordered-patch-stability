from wp_common import *

class Gram:

    def __init__(s, f):
        s.f = f
        nd = f.ndof
        s.shifts = sorted({tuple((int(x) for x in e['shift'])) for e in f.elements})
        s.blocks = []
        for mats in [[e['K'] for e in f.elements], [-g for g in f.Gm]]:
            diag = np.zeros((nd, nd))
            cross = np.zeros((len(s.shifts), nd, nd))
            for e, m in zip(f.elements, mats):
                i, j = (e['di'], e['dj'])
                q = s.shifts.index(tuple((int(x) for x in e['shift'])))
                diag[np.ix_(i, i)] += m[:6, :6]
                diag[np.ix_(j, j)] += m[6:, 6:]
                cross[q][np.ix_(i, j)] += m[:6, 6:]
            s.blocks.append((diag, cross))
        s.sh = np.array(s.shifts)

    def wfun(s, C, R, shape):
        f = s.f
        rho = np.zeros(len(C))
        for fr in f.frac:
            rho = np.maximum(rho, la.norm((C + fr) @ f.A, axis=1))
        t = rho / R
        w = {'j0': np.sinc, 'cos2': lambda t: np.cos(np.pi * t / 2) ** 2, 'par': lambda t: 1 - t * t}[shape](t)
        return np.where(t < 1, w, 0.0)

    def window(s, R, shape='j0'):
        f = s.f
        lim = np.ceil(R * la.norm(la.inv(f.A), axis=0) + np.max(abs(f.frac), axis=0) + 3).astype(int)
        s.R = R
        yz = np.stack(np.meshgrid(np.arange(-lim[1], lim[1] + 1), np.arange(-lim[2], lim[2] + 1), indexing='ij'), -1).reshape(-1, 2)
        cells = []
        w0 = []
        for x in range(-lim[0], lim[0] + 1):
            C = np.c_[np.full(len(yz), x), yz]
            w = s.wfun(C, R, shape)
            nz = w > 0
            cells.append(C[nz].astype(np.int32))
            w0.append(w[nz])
        s.cells = np.concatenate(cells)
        s.w0 = np.concatenate(w0)
        s.prod = np.empty((len(s.sh), len(s.w0)))
        for st in range(0, len(s.w0), 200000):
            c = s.cells[st:st + 200000]
            for q, sh in enumerate(s.sh):
                s.prod[q, st:st + 200000] = s.w0[st:st + 200000] * s.wfun(c + sh, R, shape)
        return len(s.w0)

    def F(s, deltas, chunk=20000):
        nd = len(deltas)
        out = np.zeros((len(s.sh), nd), complex)
        o0 = np.zeros(nd, complex)
        for a in range(0, len(s.cells), chunk):
            E = np.exp(2j * np.pi * (s.cells[a:a + chunk] @ deltas.T))
            out += s.prod[:, a:a + chunk] @ E
            o0 += s.w0[a:a + chunk] ** 2 @ E
        return (out, o0)

    def Fgrid(s, D, rng, chunk=30000):
        na, nb, nc = [2 * r + 1 for r in rng]
        out = np.zeros((len(s.sh), na, nb * nc), complex)
        o0 = np.zeros((na, nb * nc), complex)
        for st in range(0, len(s.cells), chunk):
            c = s.cells[st:st + chunk]
            z = [np.exp(2j * np.pi * (c @ D[j]))[:, None] ** np.arange(-rng[j], rng[j] + 1)[None, :] for j in range(3)]
            P23 = (z[1][:, :, None] * z[2][:, None, :]).reshape(len(c), -1)
            pr = s.prod[:, st:st + chunk]
            w2 = s.w0[st:st + chunk] ** 2
            for a in range(na):
                out[:, a] += pr * z[0][:, a][None, :] @ P23
                o0[a] += w2 * z[0][:, a] @ P23
        return (out.reshape(len(s.sh), na, nb, nc), o0.reshape(na, nb, nc))

    def gram(s, ks, Phi, ints=None, pre=None):
        n = len(ks)
        if ints is None:
            dl = (ks[None, :, :] - ks[:, None, :]).reshape(-1, 3)
            key = np.round(dl, 12)
            uniq, inv = np.unique(key, axis=0, return_inverse=True)
        else:
            di = (ints[None, :, :] - ints[:, None, :]).reshape(-1, 3)
            ud, inv = np.unique(di, axis=0, return_inverse=True)
            D = np.linalg.lstsq(np.c_[ints, np.ones(n)], ks, rcond=None)[0][:3]
            uniq = ud @ D
        inv = np.asarray(inv).reshape(n, n)
        if pre is not None:
            Fg, F0g, rng = pre
            ix = tuple((ud + np.array(rng)).T)
            Fs = Fg[(slice(None),) + ix]
            F0 = F0g[ix]
        else:
            Fs, F0 = s.F(uniq)
        out = []
        for diag, cross in s.blocks:
            G = F0[inv] * (Phi.conj().T @ diag @ Phi)
            for q, sh in enumerate(s.sh):
                X = Phi.conj().T @ cross[q] @ Phi
                Xd = Phi.conj().T @ cross[q].T @ Phi
                pb = np.exp(2j * np.pi * (ks @ sh))
                G = G + Fs[q][inv] * (X * pb[None, :] + Xd * pb.conj()[:, None])
            out.append((G + G.conj().T) / 2)
        return out

def ritz(Kg, Hg, tol=1e-09):
    lam, V = la.eigh(Kg)
    keep = lam > tol * lam[-1]
    T = V[:, keep] / np.sqrt(lam[keep])
    mu, Y = la.eigh(T.conj().T @ Hg @ T)
    c = T @ Y[:, -1]
    return (1 / mu[-1] if mu[-1] > 0 else np.inf, c, int(keep.sum()))
