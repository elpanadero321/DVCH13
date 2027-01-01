import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import dvch_vs_lcdm_real as m
from uvhde_cosmology import UVHDEPlanckCosmology

UV = {"Om": 0.30680624, "H0": 68.080688, "rd": 147.29274, "M": -19.403222}
LC = {"Om": 0.30969382, "H0": 67.744064, "rd": 147.30399, "M": None}

# w_DE(z) for UV-HDE
cosmo = UVHDEPlanckCosmology(H0=UV["H0"], Omega_m0=UV["Om"])
z = np.linspace(0.0, 3.0, 600)
w = np.asarray([float(cosmo.w_eff(zi)) for zi in z])
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(z, w, lw=2.2, color="C3", label=r"UV-HDE $w_{\rm DE}(z)$")
ax.axhline(-1.0, color="k", ls="--", lw=1.0, label=r"$w=-1$")
ax.axhline(-5.0/3.0, color="gray", ls=":", lw=1.0, label=r"$-5/3$ (matter era)")
ax.axhline(-2.0, color="gray", ls="-.", lw=1.0, label=r"$-2$ (radiation era)")
zc = z[np.where(np.diff(np.sign(w + 1.0)))[0][0]] if np.any(np.diff(np.sign(w + 1.0))) else np.nan
ax.axvline(zc, color="C0", ls=":", lw=1.2, label=fr"$w=-1$ crossing $z\simeq{zc:.2f}$")
ax.scatter([0.0], [w[0]], color="C3", zorder=5)
ax.annotate(fr"$w_{{\rm DE}}(0)={w[0]:.3f}$", xy=(0.0, w[0]),
            xytext=(0.22, w[0] + 0.16), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=10)
ax.set_xlabel("z")
ax.set_ylabel(r"$w_{\rm DE}(z)$")
ax.set_title("UV-HDE dark-energy equation of state (joint best fit)", pad=12)
ax.set_xlim(0, 3)
ax.set_ylim(-2.15, -0.72)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig("figures/uvhde_wde_z.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Residuals: CC, DESI DR1 BAO, Pantheon+
sne = m.load_pantheon()
z_hd, z_hel, mb, dmb, cov, cinv = sne
M_lc = -19.406459
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
abel = {"lcdm": r"$\Lambda$CDM", "uvhde": "UV-HDE"}
colors = {"lcdm": "C0", "uvhde": "C3"}
markers = {"lcdm": "o", "uvhde": "s"}
pars = {"lcdm": (LC["Om"], LC["H0"], LC["rd"], M_lc), "uvhde": (UV["Om"], UV["H0"], UV["rd"], UV["M"])}

ax = axes[0]
for model, ka in (("lcdm", -0.01), ("uvhde", 0.01)):
    Om, H0, rd, M = pars[model]
    e2f, cumf = m.model_functions(model, Om, H0)
    zc_, Hobs, sig = m.cc_data[:, 0], m.cc_data[:, 1], m.cc_data[:, 2]
    Hth = H0 * np.sqrt(e2f(zc_))
    ax.errorbar(zc_ + ka, (Hobs - Hth) / sig, yerr=1, fmt=markers[model], ms=4,
                capsize=2, color=colors[model], alpha=0.85, label=abel[model])
ax.axhline(0, color="k", ls="--", lw=0.6)
ax.set_xlabel("z"); ax.set_ylabel(r"$(H_{\rm obs}-H_{\rm mod})/\sigma$")
ax.set_title(f"Cosmic chronometers ({len(m.cc_data)} points)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

ax = axes[1]
kind_style = {"DM_rd": dict(marker="o", label=r"$D_M/r_d$"), "DH_rd": dict(marker="^", label=r"$D_H/r_d$"), "DV_rd": dict(marker="s", label=r"$D_V/r_d$")}
first = True
for model, ka in (("lcdm", -0.02), ("uvhde", 0.02)):
    Om, H0, rd, M = pars[model]
    e2f, cumf = m.model_functions(model, Om, H0)
    for tracer, ztr, obs_list, corr in m.desi_data:
        ztr = float(ztr)
        d_m = m.c_speed / H0 * float(cumf(ztr))
        d_h = m.c_speed / (H0 * np.sqrt(float(e2f(ztr))))
        for kind, val, sigma in obs_list:
            if kind == "DM_rd": th = d_m / rd
            elif kind == "DH_rd": th = d_h / rd
            else: th = (ztr * d_m**2 * d_h) ** (1.0 / 3.0) / rd
            st = kind_style.get(kind, dict(marker="s", label=str(kind)))
            lbl = f"{abel[model]} {st['label']}" if first else None
            ax.errorbar([ztr + ka], [(val - th) / sigma], yerr=1, fmt=st["marker"], ms=5,
                        capsize=3, color=colors[model],
                        markerfacecolor=colors[model] if kind != "DV_rd" else "none",
                        alpha=0.85, label=lbl)
        first = False
ax.axhline(0, color="k", ls="--", lw=0.6)
ax.set_xlabel("z"); ax.set_ylabel(r"$(\mathcal{O}_{\rm obs}-\mathcal{O}_{\rm mod})/\sigma$")
ax.set_title("DESI DR1 BAO (12 observables: circles $D_M$, triangles $D_H$, open squares $D_V$)")
hm=[Line2D([0],[0],color='C0',marker='o',ls='',label=r'$\Lambda$CDM'),Line2D([0],[0],color='C3',marker='s',ls='',label='UV-HDE')]
hk=[Line2D([0],[0],color='k',marker='o',label=r'$D_M/r_d$'),Line2D([0],[0],color='k',marker='^',label=r'$D_H/r_d$'),Line2D([0],[0],color='k',marker='s',mfc='none',label=r'$D_V/r_d$')]
l1=ax.legend(handles=hm,fontsize=7,loc='upper left'); ax.add_artist(l1); ax.legend(handles=hk,fontsize=7,loc='lower right'); ax.grid(True, alpha=0.3)

ax = axes[2]
bins = np.linspace(0.01, 2.30, 30)
for model, ka in (("lcdm", -0.012), ("uvhde", 0.012)):
    Om, H0, rd, M = pars[model]
    e2f, cumf = m.model_functions(model, Om, H0)
    dl = (1.0 + z_hel) * m.c_speed / H0 * cumf(z_hd)
    mu = 5.0 * np.log10(dl) + 25.0
    delta = mb - (mu + M)
    idx = np.digitize(z_hd, bins)
    centers, meds, errs = [], [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() >= 5:
            centers.append(0.5 * (bins[b-1] + bins[b]) + ka)
            wgt = dmb[sel] ** -2
            meds.append(float(np.sum(delta[sel] * wgt) / np.sum(wgt)))
            errs.append(float(np.sqrt(1.0 / np.sum(wgt))))
    ax.errorbar(centers, meds, yerr=errs, fmt=markers[model], ms=4, capsize=2,
                color=colors[model], label=abel[model], alpha=0.85)
ax.axhline(0, color="k", ls="--", lw=0.6)
ax.set_xlabel("z"); ax.set_ylabel(r"$\langle\Delta\mu\rangle_{\rm bin}$")
ax.set_title(f"Pantheon+ residuals ({len(z_hd)} SNe; bins $\Delta z=0.079$)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

fig.suptitle("Final joint-fit residuals: UV-HDE vs $\\Lambda$CDM (Planck+CC+BAO+Pantheon+)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("figures/uvhde_joint_residuals.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("wrote figures/uvhde_wde_z.png and figures/uvhde_joint_residuals.png")
