# RUN_FULL_BATTERY.md — Running the available DVCH validation

> Guide to run the available DVCH validation checks on a capable Linux machine.
> This document complements `README_INSTALL.md` and `env.sh.example`. It describes
> available validation steps and how to use separately obtained dependency archives.
> The current checkout lacks a Cobaya YAML required by the Planck MCMC entry points,
> so that run is not reproducible from these instructions.
>
> **Integrity note (repo policy).** Never report priors, spectra, posteriors, or convergence numbers that were not produced by an
> actual converged run. This guide only tells you *how* to run; it does not assert any scientific result.

---

## 0. Why a dedicated machine is required

The full physics run needs components that cannot be installed in a restricted or offline sandbox:

- Internet access (or pre-staged wheels) for `scipy`, `cython`, `mpi4py`, `emcee`, `getdist`, `cobaya`, `camb`, `classy`.
- A Fortran toolchain (`gfortran`) and MPI (`mpirun`) to build the patched CAMB and the Planck `clik`/`plik` likelihood.
- Adequate hardware: recommended **>= 8 physical cores** and **>= 16 GB RAM** for the Planck high-l TTTEEE run.

If any of these is missing, only the pure-Python late-time battery (CC + BAO) will run. Even with these dependencies, the Planck
high-l MCMC cannot be started from this checkout until its missing configuration is supplied.

---

## 1. Dependency archives

Create a `pkgs/` directory next to the repository and place the required external archives there. They are not included in this repository:

| Archive | Purpose |
| --- | --- |
| `cobaya-3.6.2.zip` | Cobaya sampler (offline install) |
| `class_public-master.zip` | CLASS Boltzmann code (`classy`) |
| `COM_Likelihood_Code-v3.0_R3.01.tar.gz` | Planck 2018 likelihood code (`clik`/`plik`) |
| `COM_Likelihood_Data-extra-lensing-ext_R3.00.tar.gz` | Planck low-l + lensing likelihood data |
| `DataRelease-main.zip` | Planck high-l `plik` data (**required** for the full high-l run) |

---

## 2. Build and install (offline friendly)

> `README_INSTALL.md` is the installation reference. The steps below show how to use the archives above.

```bash
# 2.1 Isolated environment
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip wheel

# 2.2 Core scientific stack (needs internet or a local wheelhouse)
pip install -r requirements.txt
pip install -r requirements-cmb.txt   # scipy, cython, mpi4py, emcee, getdist, camb, classy

# 2.3 Cobaya from the shipped archive
unzip -q pkgs/cobaya-3.6.2.zip -d build/
pip install ./build/cobaya-3.6.2

# 2.4 CLASS (classy) from the shipped archive
unzip -q pkgs/class_public-master.zip -d build/
make -C build/class_public-master -j"$(nproc)"
(cd build/class_public-master/python && pip install .)

# 2.5 Planck likelihood CODE (clik/plik) via its own waf build
tar xf pkgs/COM_Likelihood_Code-v3.0_R3.01.tar.gz -C build/
cd build/code/plc_3.0/plc-3.01
./waf configure --install_all_deps
./waf install
cd -

# 2.6 Planck likelihood DATA (low-l + lensing)
tar xf pkgs/COM_Likelihood_Data-extra-lensing-ext_R3.00.tar.gz -C data/

# 2.7 Planck high-l plik DATA
unzip -q pkgs/DataRelease-main.zip -d data/
```

Build the patched CAMB fork as documented in `README_INSTALL.md` (requires
`gfortran`). The DVCH Fortran source is `camb_patch/DVCHModel.f90`; the Python
background implementation is `dvch_camb_background.py`, and the cross-check
is `dvch_camb_crosscheck.py`.

---

## 3. Configure the environment

```bash
cp env.sh.example env.sh
# Edit env.sh and set at least:
#   DVCH_CLIK_LIB_DIR, DVCH_CLIK_EGG, DVCH_CAMB_ROOT
#   DVCH_PLANCK_LIKELIHOOD, DVCH_PLANCK_LOWL, DVCH_PLANCK_LOWE, DVCH_PLANCK_LENSING
#   LD_LIBRARY_PATH  (must include the clik lib dir)
source env.sh
```

---

## 4. Preflight (fail fast before the long run)

```bash
python dvch_planck_preflight.py        # checks paths, data, and importability
python dvch_planck_clik_smoke.py       # clik self-check; compare against the values in README_INSTALL.md
```

Do not start the full MCMC until preflight and the clik smoke test pass.
For the fixed conserved-fluid branch, `uvhde_joint_preflight.py` also checks the
CAMB background against the model through `z=10^4` and requires a maximum
relative difference below `10^-3`. Its background uses conserved baryon/CDM
plus CAMB photon and neutrino densities (`mnu=0.06 eV`, `N_eff=3.046`, one
massive species); the same neutrino settings are explicit for both model
branches. Existing chains and comparison tables predate this correction and
must not be treated as results from this updated prescription.

---

## 5. Run the full validation battery

Unit + physics battery (late-time CC + DESI DR1 BAO, background, growth/sigma8, CAMB cross-check, joint real-data fit,
double-slit congruence). On Windows the orchestrator is `run_full_battery.ps1`; on Linux run the equivalent steps:

```bash
python -m pytest tests/ -q                 # unit tests
python dvch_camb_crosscheck.py             # background cross-check vs CAMB
python dvch_growth_diagnostic.py           # growth / sigma8, S8
python dvch_vs_lcdm_real.py             # late-time fit: Pantheon+1580 + DESI DR1 + CC (chi2/AIC/BIC/MCMC)
python dvch_double_slit.py                 # double-slit congruence check
python dvch_verify_doc_numbers.py          # verify the numbers quoted in the paper match the CSV outputs
```

---

## 6. Planck MCMC status

`run_dvch_cobaya_full_highl.py` requires `dvch_cobaya_short.yaml`;
`launch_wideprior.sh` requires `dvch_cobaya_wideprior.yaml`. Neither
configuration is present in the checkout. Do not launch the Planck run or
claim convergence until the appropriate configuration is supplied.

For already existing chains, the diagnostics command and criteria are
documented in `README_INSTALL.md`. The saved joint UV-HDE comparison and its
convergence limitations are in `chains/uvhde_joint_full/FINAL_COMPARISON.md`.

### Bounded DR2 local minimization

For the joint Planck + DESI DR2 + Pantheon+ + CC runner,
`UVHDE_MINIMIZE_MAX_EVALS` sets Cobaya's evaluation limit per start
(positive integer; default `2000`), with two starts per model. Set the same
limit for UV-HDE and ΛCDM. This is a computational cap, not a convergence
criterion: if the optimizer reaches it, the reported fit is only a bounded
local result and must not be presented as a verified global minimum.

### Cross-seeding

`cross_seed_uvhde_joint.py` restarts ΛCDM from the saved UV-HDE best fit and
UV-HDE from the saved ΛCDM best fit, with the same likelihood and evaluator
limit. A reduction of more than about one unit in the poorly converged baseline
is evidence that the original comparison's Δχ² was inflated. Cross-seeding only
tests convergence around the supplied seeds; it does not certify a global
minimum.

---

## 7. Reproducibility checklist

- [ ] `requirements*.txt` installed; `cobaya`, `classy`, `camb` import cleanly.
- [ ] `clik` builds and `dvch_planck_clik_smoke.py` matches the README self-check values.
- [ ] Patched CAMB compiled; `dvch_camb_crosscheck.py` passes.
- [ ] Preflight passes.
- [ ] Supply the missing Cobaya configuration before attempting the Planck MCMC.
- [ ] If a Planck MCMC is run, verify its chain diagnostics before reporting results.
- [ ] `dvch_verify_doc_numbers.py` confirms the manuscript numbers match the produced CSVs.
