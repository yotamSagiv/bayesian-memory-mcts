#!/bin/bash
#SBATCH --job-name=bmm-frontier
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# Required --export vars:
#   PROJECT_DIR : absolute path to the bayesian-memory-mcts checkout on della
#   CONDA_ENV   : conda env with bulletchess + numpy
#   LC0_PATH    : path to the lc0 binary (defaults to `lc0` on PATH)
#   LC0_BACKEND : lc0 backend for CPU nodes (e.g. blas or eigen); empty = lc0 default

module purge
module load anaconda3/2023.3
conda activate "${CONDA_ENV}"

cd "${PROJECT_DIR}"
mkdir -p logs results

BACKEND_ARG=""
if [ -n "${LC0_BACKEND}" ]; then
    BACKEND_ARG="--backend ${LC0_BACKEND}"
fi

python frontier_experiment.py \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --repeats 3 \
    --lc0-path "${LC0_PATH:-lc0}" \
    ${BACKEND_ARG} \
    --out results/frontier_full.json
