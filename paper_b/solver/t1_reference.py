from t1_environment import *
from t1_mechanics import build
import t1_search as search
from t1_classify_reference import classify
tag = sys.argv[1]
c = next((c for c in read(P / 't1_draw.json')['cases'] if c['tag'] == tag))
pred = read(P / f't1_prediction_{tag}.json')
start = time.perf_counter()
cpu = time.process_time()
stop, peak = guard('reference_' + tag)
try:
    f = build(c)
    out = search.search(f, c, pred)
    out['symmetry'] = classify(f, c, out)
    out.update()
    dump(f't1_reference_{tag}.json', out)
    print('REFERENCE DONE', tag, out['first']['pressure'], out['search_pass'], flush=True)
except Exception:
    raise
finally:
    stop.set()
