from t2_environment import *
from t2_mechanics import build
import t2_search as search
from t2_classify_reference import classify
tag = sys.argv[1]
c = next((c for c in read(P / 't2_draw.json')['cases'] if c['tag'] == tag))
pred = read(P / f't2_prediction_{tag}.json')
start = time.perf_counter()
cpu = time.process_time()
stop, peak = guard('reference_' + tag)
try:
    f = build(c)
    if pred.get('p_pred') is None:
        pred = dict(pred, p_pred=float(f.p0), bloch_vectors=read(W / 'r12_protocol.json')['search']['bloch_vectors'])
    out = search.search(f, c, pred)
    out['symmetry'] = classify(f, c, out)
    out.update()
    dump(f't2_reference_{tag}.json', out)
    print('REFERENCE DONE', tag, out['first']['pressure'], out['search_pass'], flush=True)
except Exception:
    raise
finally:
    stop.set()
