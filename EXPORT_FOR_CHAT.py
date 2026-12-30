import json, numpy as np
out = {}
try:
    import dvch_vs_lcdm_real as late
    out["cc"] = np.asarray(late.cc_data).tolist()
except Exception as e:
    out["cc_error"] = repr(e)
try:
    from realdata import desi_dr2
    d = desi_dr2.load_desi_dr2()
    for a in dir(d):
        if a.startswith("_"): continue
        v = getattr(d, a)
        if isinstance(v, np.ndarray):
            out["desi_" + a] = v.tolist()
        elif isinstance(v, (list, tuple)):
            try: out["desi_" + a] = np.asarray(v).tolist()
            except Exception: pass
        elif isinstance(v, (int, float, str)):
            out["desi_" + a] = v
except Exception as e:
    out["desi_error"] = repr(e)
print(json.dumps(out))
