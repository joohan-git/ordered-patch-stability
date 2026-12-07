from l1c_crystals import *
import csv, zipfile
pass

def extend(f, force, d):
    begin = time.process_time()
    set_stress(f, force, np.array(d['T']))
    f.affine_matrices()
    K, HH = (f.affineK, f.affineH)
    C0 = schur(K, 9)
    oldac = d['acoustic']
    oldbound = oldac['lower_bound']
    gamma = d['sectors']['O']
    finite = d['sectors']['B']
    upper = min(gamma * (1 - 1e-09), finite * 1.00301)
    inherited = [np.array(oldac['dense80_at_bound']['direction']), np.array(oldac['at_bound']['direction'])]
    small = np.array(d['bloch_k'])
    if la.norm(small) < 0.06:
        n = la.solve(f.A, small)
        inherited.append(n / la.norm(n))
    evaluations = []
    last = []

    def setup(count):
        dd = np.vstack([directions(count), DIR26, inherited])
        q0 = np.einsum('ajbl,nj,nl->nab', C0.reshape(3, 3, 3, 3), dd, dd)
        return (dd, np.linalg.inv(np.linalg.cholesky(q0)))
    dd, li = setup(20000)

    def ac(p, dd=dd, li=li):
        if time.process_time() - begin > 600:
            raise TimeoutError('600 CPU-second acoustic completion guard')
        C = schur(K - p * HH, 9)
        q = np.einsum('ajbl,nj,nl->nab', C.reshape(3, 3, 3, 3), dd, dd)
        vals = np.linalg.eigvalsh(li @ q @ li.transpose(0, 2, 1))[:, 0]
        ix = np.argsort(vals)
        seeds = []
        for i in ix:
            if all((abs(float(dd[i] @ n)) < 0.995 for n in seeds)):
                seeds.append(dd[i])
            if len(seeds) == 6:
                break
        seeds += last[-2:]
        low = (float(vals[ix[0]]), dd[ix[0]])

        def fun(n):
            n = n / la.norm(n)
            B = np.kron(np.eye(3), n[:, None])
            return float(la.eigvalsh(B.T @ C @ B, B.T @ C0 @ B, check_finite=False)[0])
        for n in seeds:
            o = minimize(fun, n, method='Nelder-Mead', options=dict(maxiter=250, xatol=2e-08, fatol=2e-11))
            if o.fun < low[0]:
                low = (float(o.fun), o.x / la.norm(o.x))
        last.append(low[1])
        r = dict(pressure=p, value=low[0], direction=low[1], dense_min=float(vals[ix[0]]), directions=len(dd))
        evaluations.append(r)
        return r
    at = ac(upper)
    d80, l80 = setup(80000)
    at80 = ac(upper, d80, l80)
    if min(at['value'], at80['value']) <= 0:
        use80 = at80['value'] < at['value'] - 1e-08 or at['value'] > 0
        fun = (lambda p: ac(p, d80, l80)) if use80 else ac
        root = brentq(lambda p: fun(p)['value'], 0, upper, xtol=upper * 1e-10, rtol=1e-10)
        ar = ac(root, d80, l80)
        if ar['value'] < -1e-08:
            root = brentq(lambda p: ac(p, d80, l80)['value'], 0, root, xtol=upper * 1e-10, rtol=1e-10)
            ar = ac(root, d80, l80)
        acoustic = dict(censored=False, pressure=root, at_root=ar, extended_bracket_upper=upper)
    else:
        acoustic = dict(censored=True, lower_bound=upper, at_bound=at, dense80_at_bound=at80)
    old = dict(pressure=d['pressure'], winner=d['winner'], ties=d['ties'], acoustic=d['acoustic'])
    d['acoustic'] = acoustic
    if not acoustic['censored']:
        d['sectors']['A'] = acoustic['pressure']
    winner = min(d['sectors'], key=d['sectors'].get)
    threshold = d['sectors'][winner]
    d.update(pressure=threshold, winner=winner, ties=[k for k, v in d['sectors'].items() if v / threshold <= 1.003], applied=threshold / d['s'])
    assert threshold <= old['pressure'] * (1 + 1e-12)
    d['acoustic_evaluations'] += evaluations
    cost = time.process_time() - begin
    pass
    mem = PROC.memory_info()
    d['acoustic_completion'] = dict(old=old, relative_threshold_change=threshold / old['pressure'] - 1, old_lower_bound=oldbound, new_upper_bound=upper)
    return d

def main_completion():
    rows = {r['net']: r for r in csv.DictReader((H / 'l1a_rows.csv').open())}
    files = sorted(H.glob('l1c_crystal_*.json')) + sorted(H.glob('l1c_refined_*.json'))
    assert len(files) == 286, len(files)
    archive = H / 'l1c_before_acoustic_completion.zip'
    if not archive.exists():
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.name)
    receipt = []
    for fn in files:
        d = read(fn)
        assert 'error' not in d, fn
        if not d['acoustic']['censored'] or 'acoustic_completion' in d:
            continue
        r = rows[d['net']]
        o = read(H / f"l1a_case_{r['tag']}.json")
        p = read(P / o['source'])
        exp = 't1' if r['condition'] in 'ABC' else 't2'
        g = read(RT / f"{exp}_graph_{r['net']}.json")
        phase = d['phase']
        alpha = p['rin' if phase == 'soft' else 'rout']
        f = ConsistentFrame(r['net'], alpha, p['div'], hydrate(g))
        force, C, _ = response_basis(f)
        before = hashlib.sha256(fn.read_bytes()).hexdigest()
        result = extend(f, force, d)
        dump(fn.name, result)
        after = hashlib.sha256(fn.read_bytes()).hexdigest()
        receipt.append(dict(file=fn.name, old_class=result['acoustic_completion']['old']['winner'], new_class=result['winner'], relative_change=result['acoustic_completion']['relative_threshold_change']))
        dump('l1c_acoustic_completion_progress.json', dict(rows=receipt))
        print('ACOUSTIC', r['net'], phase, d.get('path', 'refined'), result['winner'], '/'.join(result['ties']), flush=True)
        del f
        gc.collect()
    allstates = [read(p) for p in files]
    completed = [dict(file=p.name, **d['acoustic_completion']) for p, d in zip(files, allstates) if 'acoustic_completion' in d]
    dump('l1c_acoustic_completion.json', dict(total_states=len(files), completed=completed, archive=str(archive)))
if __name__ == '__main__':
    main_completion()
