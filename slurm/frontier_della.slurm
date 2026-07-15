#!/bin/bash
#SBATCH --job-name=bmm-frontier
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x-%j.out

# Runs on a GPU node: the lc0 binary is dynamically linked against CUDA 12
# (libcublas.so.12 etc.), which only exists on della's GPU nodes — same
# reason every CTS lc0 job requests --gres=gpu:1. All worker processes
# share the one GPU; the maia net is tiny so contention is negligible.
#
# Required --export vars:
#   PROJECT_DIR : absolute path to the bayesian-memory-mcts checkout on della
#   CONDA_ENV   : conda env with bulletchess + numpy
#   LC0_PATH    : path to the lc0 binary (defaults to `lc0` on PATH)
#   LC0_BACKEND : lc0 backend (empty = lc0 default, cuda-auto)
#   EXTRA_ARGS  : optional extra frontier_experiment.py flags, e.g.
#                 "--limit 3 --repeats 1 --out results/smoke.json" for a smoke run

module purge
module load cudatoolkit/12.8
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
    --repeats 1 \
    --lc0-path "${LC0_PATH:-lc0}" \
    ${BACKEND_ARG} \
    --out results/frontier_full.json \
    ${EXTRA_ARGS}
