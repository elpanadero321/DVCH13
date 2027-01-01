import os, sys, json, glob, hashlib, inspect, importlib, re, datetime, traceback
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
def p(*a): print(*a, flush=True)
def sec(t): p("\n" + "="*72 + "\n" + t + "\n" + "="*72)
R = {"timestamp": datetime.datetime.now().isoformat()}

sec("G0 ENTORNO")
import platform
p("python", sys.version.split()[0], "|", platform.platform())
for m in ["numpy","scipy","camb","cobaya","getdist","pybobyqa"]:
    try:
        mod = importlib.import_module(m); p(m, getattr(mod,"__version__","?"))
    except Exception as e:
        p(m, "NO_DISPONIBLE", type(e).__name__)

sec("G1 INVENTARIO / PROCEDENCIA")
inv = []
files = sorted(glob.glob("chains/**/*bestfit*", recursive=True)) + \
        sorted(glob.glob("chains/**/*.json", recursive=True)) + \
        sorted(glob.glob("chains/**/*.converge", recursive=True))
for f in files:
    try:
        st = os.stat(f)
        h = hashlib.sha256(open(f,"rb").read()).hexdigest()[:16]
        mt = datetime.datetime.fromtimestamp(st.st_mtime).isoformat()
        inv.append({"file": f, "mtime": mt, "sha16": h, "size": st.st_size})
        p(f"{mt}  {h}  {st.st_size:>9}  {f}")
    except Exception as e:
        p("ERR", f, e)
R["inventory"] = inv

sec("G2 CONFIG / PATRONES")
pat = re.compile(r"max_evals|best_of|\b2000\b|dr1|dr2|desi|bao|Q\s*=\s*0|beta|accuracyboost|lmax|kmax", re.I)
for f in sorted(glob.glob("*.yaml")) + sorted(glob.glob("*.yml")) + sorted(glob.glob("*.py")):
    try: lines = open(f, encoding="utf-8", errors="replace").read().splitlines()
    except Exception: continue
    hits = [(i+1, l.strip()) for i, l in enumerate(lines) if pat.search(l)]
    if hits:
        p("\n-- " + f)
        for i, l in hits[:40]: p(f"{i:5d}: {l[:170]}")

sec("G3 YAML COMPLETO (los joint)")
for f in sorted(glob.glob("*.yaml")) + sorted(glob.glob("*.yml")):
    if "joint" in f.lower() or "uvhde" in f.lower() or "lcdm" in f.lower():
        p("\n########## " + f + " ##########")
        try: p(open(f, encoding="utf-8", errors="replace").read())
        except Exception as e: p("ERR", e)

sec("G4 INTROSPECCION uvhde_cosmology")
target = None
try:
    import uvhde_cosmology as uc
    for n, o in vars(uc).items():
        if inspect.isclass(o):
            meths = [m for m in dir(o) if not m.startswith("_")]
            p("class", n, "| methods:", meths[:40])
            try: p("   __init__", inspect.signature(o.__init__))
            except Exception: pass
            if target is None and any("E2" in m for m in meths): target = (n, o)
except Exception:
    traceback.print_exc()

sec("G5 ANCLAS DE FONDO")
anchors = [(0.0, 1.0), (0.5, 1.797957), (1.0, 3.1773085)]
gate_bg = "UNKNOWN"
if target:
    n, o = target
    m = [x for x in dir(o) if "E2" in x][0]
    p("usando clase", n, "metodo", m)
    inst = None
    for kw in [dict(H0=67.36, Omega_m0=0.315, Omega_r0=9.2e-5),
               dict(H0=67.36, Om0=0.315, Or0=9.2e-5),
               dict(H0=67.36, omega_m=0.315, omega_r=9.2e-5),
               dict(H0=67.36, Om=0.315, Or=9.2e-5)]:
        try:
            inst = o(**kw); p("instancio OK con", kw); break
        except Exception as e:
            p("instancio FAIL", kw, type(e).__name__)
    if inst is not None:
        f = getattr(inst, m); ok = True
        for z, want in anchors:
            try:
                got = float(f(z)); rel = abs(got-want)/max(1.0, abs(want))
                good = rel < 1e-6; ok &= good
                p(f"E2({z}) = {got:.10f}  esperado {want}  rel {rel:.2e}  {'OK' if good else 'FAIL'}")
            except Exception as e:
                p("FAIL llamando", m, z, e); ok = False
        gate_bg = "PASS" if ok else "FAIL"
else:
    p("No se encontro clase con metodo E2")
p("GATE_BACKGROUND =", gate_bg); R["gate_background"] = gate_bg

sec("G6 INTROSPECCION likelihood / runners")
for mod in ["uvhde_joint_likelihood", "run_uvhde_joint_mcmc", "run_dvch_cobaya_lcdm", "dvch_vs_lcdm_real"]:
    try:
        mm = importlib.import_module(mod)
        p("\n--", mod)
        for n, o in vars(mm).items():
            if inspect.isfunction(o) or inspect.isclass(o):
                try: p("  ", n, inspect.signature(o))
                except Exception: p("  ", n)
    except Exception as e:
        p("--", mod, "NO_IMPORTABLE", type(e).__name__)

sec("G7 COMO SE OBTIENE H(z) / CAMB (scan de fuente)")
pat2 = re.compile(r"camb|get_model|provider|get_H|angular_diameter|comoving|results\.|DarkEnergy|ppf|w_a|set_w", re.I)
for f in ["uvhde_joint_likelihood.py", "uvhde_cosmology.py", "run_uvhde_joint_mcmc.py", "run_dvch_cobaya_lcdm.py"]:
    if not os.path.exists(f): continue
    p("\n-- " + f)
    for i, l in enumerate(open(f, encoding="utf-8", errors="replace").read().splitlines()):
        if pat2.search(l): p(f"{i+1:5d}: {l.strip()[:170]}")

sec("G8 CONVERGENCIA (solo lectura)")
gate_cv = "UNKNOWN"
try:
    from getdist import loadMCSamples
    roots = sorted({os.path.splitext(f)[0] for f in glob.glob("chains/**/*.1.txt", recursive=True)})
    p("roots detectados:", roots)
    for r in roots:
        try:
            s = loadMCSamples(r, settings={"ignore_rows": 0.3})
            p("\n####", r)
            p(s.getMargeStats())
            try: p("CONVERGE:", s.getConvergeStats())
            except Exception as e: p("getConvergeStats no disponible:", type(e).__name__)
        except Exception as e:
            p("load FAIL", r, type(e).__name__, e)
    gate_cv = "REVISAR_SALIDA"
except Exception as e:
    p("getdist no disponible:", type(e).__name__)
p("GATE_CONVERGENCE =", gate_cv); R["gate_convergence"] = gate_cv

sec("RESUMEN")
p(json.dumps(R, indent=2, default=str))
open("GATE_REPORT.json","w").write(json.dumps(R, indent=2, default=str))
p("\nReporte guardado en GATE_REPORT.json")
