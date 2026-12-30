#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh >/dev/null

echo "This launcher targets archived DESI DR1 chains and cannot be used with the active DESI DR2 likelihood." >&2
echo "Use launch_uvhde_joint_mcmc.sh to start both models in a fresh DR2 output directory." >&2
exit 2

export OMP_NUM_THREADS="${UVHDE_OMP_THREADS:-2}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export UVHDE_MODEL=lcdm
export UVHDE_SAMPLER=mcmc
export UVHDE_CHAIN_OUTPUT="$PWD/chains/uvhde_joint_full/lcdm"
export UVHDE_COVMAT="$PWD/chains/uvhde_joint_full/uvhde_final.covmat"
export UVHDE_RMINUS1_STOP=0.03
export UVHDE_MAX_SAMPLES="${UVHDE_MAX_SAMPLES:-1000000}"
export UVHDE_OUTPUT_EVERY=60s
export UVHDE_RESUME=true
export UVHDE_CHAIN_SEED=7302

RUN_DIR="$PWD/chains/uvhde_joint_full"
echo "[$(date --iso-8601=seconds)] Starting lcdm with UV-HDE covmat; Rminus1_stop=0.03" | tee "$RUN_DIR/lcdm.running"
mpirun -np "${UVHDE_MPI_CHAINS:-4}" --bind-to none python3 run_uvhde_joint_mcmc.py

echo "[$(date --iso-8601=seconds)] MCMC converged; minimizing lcdm" | tee -a "$RUN_DIR/lcdm.running"
python3 run_lcdm_minimize_from_best.py

mv "$RUN_DIR/lcdm.running" "$RUN_DIR/lcdm.done"
echo "[$(date --iso-8601=seconds)] Completed lcdm" | tee -a "$RUN_DIR/lcdm.done"
