from l1c_crystals import *
import csv

def main_refined():
    rows = list(csv.DictReader((H / 'l1a_rows.csv').open()))
    updates = read(H / 'l1b_quadrature_updated_forecasts.json')['rows']
    for u in updates:
        r = next((r for r in rows if r['net'] == u['net']))
        o = read(H / f"l1a_case_{r['tag']}.json")
        p = read(P / o['source'])
        g = read(RT / f"t1_graph_{u['net']}.json")
        q = read(H / f"l1b_quadrature_{u['net']}.json")['refinements'][-1]
        sig = np.array(u['sigma_matrix'])
        sm = -np.trace(sig) / 3
        for phase, alpha, T, s in [('soft', p['rin'], np.array(q['T']), q['s']), ('matrix', p['rout'], sig / sm, sm)]:
            fn = f"l1c_refined_{u['net']}_{phase}.json"
            if (H / fn).exists() and 'error' not in read(H / fn):
                continue
            try:
                original = read(H / f"l1c_crystal_{r['tag']}_{phase}_tensor.json")
                f = ConsistentFrame(r['net'], alpha, p['div'], hydrate(g))
                force, C, _ = response_basis(f)
                ac = original['acoustic']
                direction = ac.get('at_root', ac.get('at_bound'))['direction']
                result = search(f, force, T, list(p['bloch_vectors']) + [original['bloch_k']], [direction])
                result.update(net=u['net'], phase=phase, s=s, T=T, applied=result['pressure'] / s, sources=SOURCES)
                dump(fn, result)
                print('REFINED', u['net'], phase, result['pressure'] / s, flush=True)
            except Exception:
                dump(fn, dict(net=u['net'], phase=phase, error='Numerical calculation failed; rerun to inspect the exception.'))
                raise
            gc.collect()
if __name__ == '__main__':
    main_refined()
