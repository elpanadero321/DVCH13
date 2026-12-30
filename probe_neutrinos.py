import numpy as np
from uvhde_joint_likelihood import (UVHDEJointLikelihood, BACKGROUND_SCALE_FACTORS,
                                    H0_FIDUCIAL, CAMB_NEUTRINO_SETTINGS)
L = UVHDEJointLikelihood("uvhde"); L.initialize()
t = L._neutrino_density_template
print("template[0] (a=1e-6) =", t[0], "   ESPERADO ~ 9.18e-5")
print("template[-1] (a=1)   =", t[-1])
p = L._camb.set_params(H0=H0_FIDUCIAL, ombh2=0.02237, omch2=0.12, tau=0.054,
                       As=2.1e-9, ns=0.965, lmax=2, **CAMB_NEUTRINO_SETTINGS)
bg = L._camb.get_background(p)
d = bg.get_background_densities(BACKGROUND_SCALE_FACTORS,
                                vars=["photon","neutrino","nu"], format="dict")
print("claves devueltas:", list(d.keys()))
for k, v in d.items():
    print(f"  {k}: a=1e-6 -> {v[0]:.6e}   a=1 -> {v[-1]:.6e}")
