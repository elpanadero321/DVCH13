import os, sys, json, glob, copy, time
import pandas as pd
from cobaya.yaml import yaml_load_file
from cobaya.run import run

model = sys.argv[1]
assert model in ("uvhde", "lcdm")
os.environ["UVHDE_MODEL"] = model
base = yaml_load_file("uvhde_joint.yaml")
base_params = ["H0", "ombh2", "omch2", "tau", "ln10As", "ns", "Msn"]
outdir = "chains/uvhde_joint_dr2"
os.makedirs(outdir, exist_ok=True)

def read_bf(path):
    with open(path) as f:
        header = f.readline().lstrip("#").split()
    df = pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)
    row = df.iloc[-1]
    return {k: float(row[k]) for k in header if k in row}

prev = None
p = f"{outdir}/{model}_min.bestfit.txt"
if os.path.exists(p):
    try:
        prev = read_bf(p)
    except Exception:
        prev = None

summary = []
for i, seed in enumerate([101, 202, 303]):
    info = copy.deepcopy(base)
    if i == 0 and prev:
        for k in base_params:
            if k in prev:
                sc = 0.1
                try:
                    sc = float(info["params"][k]["ref"]["scale"]) * 0.1
                except Exception:
                    pass
                info["params"][k]["ref"] = {"dist": "norm", "loc": prev[k], "scale": sc}
    info["sampler"] = {
        "minimize": {
            "method": "bobyqa",
            "max_evals": 20000,
            "best_of": 1,
            "ignore_prior": True,
            "seed": int(seed),
            "override_bobyqa": {"rhoend": 1e-4},
        }
    }
    out = f"{outdir}/{model}_hi_s{seed}"
    info["output"] = out
    info["force"] = True
    t0 = time.time()
    err = None
    try:
        run(info)
    except Exception as e:
        err = repr(e)
    dt = time.time() - t0
    cand = sorted(glob.glob(out + "*minimum*.txt") + glob.glob(out + "*bestfit*.txt"))
    chi2 = None
    params = {}
    if cand:
        try:
            bf = read_bf(cand[-1])
            chi2 = bf.get("chi2_total")
            params = {k: bf.get(k) for k in base_params}
        except Exception as e:
            err = (err or "") + " parse:" + repr(e)
    summary.append({"seed": seed, "seconds": dt, "error": err, "files": cand, "chi2_total": chi2, "params": params})
    json.dump(summary, open(f"{outdir}/{model}_hi_summary.json", "w"), indent=2)
    print(model, seed, chi2, err, flush=True)
print("DONE", model, flush=True)
