#!/usr/bin/env bash
# Resumable UV-HDE vs LCDM joint run. Historical checkpoints are never reused.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh >/dev/null

export OMP_NUM_THREADS="${UVHDE_OMP_THREADS:-2}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export UVHDE_OUTPUT_EVERY=60s
export UVHDE_RMINUS1_STOP=0.01
export UVHDE_MAX_SAMPLES="${UVHDE_MAX_SAMPLES:-1000000}"
export UVHDE_RESUME="${UVHDE_RESUME:-true}"
export UVHDE_COVMAT="${UVHDE_COVMAT:-$PWD/dvch_prod_wide.covmat}"

RUN_DIR="$PWD/chains/uvhde_joint_full"
mkdir -p "$RUN_DIR"

python3 uvhde_joint_preflight.py --model both
if [[ "${1:-}" == "--preflight-only" ]]; then
  echo "Preflight completado; no se lanzaron cadenas."
  exit 0
fi

if [[ "${1:-}" == "--sampler-smoke" ]]; then
  export UVHDE_MODEL=uvhde
  export UVHDE_SAMPLER=mcmc
  export UVHDE_CHAIN_OUTPUT="$RUN_DIR/smoke_uvhde"
  export UVHDE_CHAIN_SEED=7399
  export UVHDE_MAX_SAMPLES=2
  export UVHDE_LEARN_PROPOSAL=false
  export UVHDE_RESUME=false
  mpirun -np 2 --bind-to none python3 run_uvhde_joint_mcmc.py
  echo "Cobaya sampler smoke completado; salida no convergida: $RUN_DIR/smoke_uvhde"
  exit 0
fi

run_model() {
  local model="$1"
  local seed="$2"
  local prefix="$RUN_DIR/$model"
  echo "[$(date --iso-8601=seconds)] Starting $model" | tee "$RUN_DIR/${model}.running"
  export UVHDE_MODEL="$model"
  export UVHDE_CHAIN_SEED="$seed"
  export UVHDE_SAMPLER=mcmc
  export UVHDE_CHAIN_OUTPUT="$prefix"
  mpirun -np "${UVHDE_MPI_CHAINS:-4}" --bind-to none python3 run_uvhde_joint_mcmc.py

  echo "[$(date --iso-8601=seconds)] MCMC converged; minimizing $model" | tee -a "$RUN_DIR/${model}.running"
  export UVHDE_SAMPLER=minimize
  export UVHDE_IGNORE_PRIOR=true
  export UVHDE_CHAIN_OUTPUT="${prefix}_min"
  python3 run_uvhde_joint_mcmc.py

  mv "$RUN_DIR/${model}.running" "$RUN_DIR/${model}.done"
  echo "[$(date --iso-8601=seconds)] Completed $model" | tee -a "$RUN_DIR/${model}.done"
}

run_model uvhde 7301
run_model lcdm 7302

python3 uvhde_joint_results.py --run-dir "$RUN_DIR"
echo "[$(date --iso-8601=seconds)] Joint pipeline finished" | tee "$RUN_DIR/pipeline.done"
