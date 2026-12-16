"""Print the CAMB density API needed by the UV-HDE background adapter."""
import os
import sys

sys.path.insert(0, os.environ["DVCH_CAMB_ROOT"])
import camb

params = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.12)
for name in dir(params):
    lowered = name.lower()
    if "omega" in lowered or "omnu" in lowered or lowered in {"h", "nnu", "mnu"}:
        try:
            print(name, getattr(params, name))
        except Exception as exc:
            print(name, type(exc).__name__, str(exc))
