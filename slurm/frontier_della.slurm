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
# share the one GPU. GPU *memory* is the binding constraint: each lc0
# process has a ~500MB floor (CUDA context + weights) that backend
# options cannot reduce, so workers x engines x 0.5GB must clear the
# card. 64 processes filled a 40GB A100 (one run stalled at 0% util,
# another ran — cliff-edge behaviour); the runner defaults to 1 engine
# per worker (32 processes ~ 19GB). max_batch=8 below trims the
# variable buffer on top of the floor.
#
# Required --export vars:
#   PROJECT_DIR : absolute path to the bayesian-memory-mcts checkout on della
#   CONDA_ENV   : conda env with bulletchess + numpy
#   LC0_PATH    : path to the lc0 binary (defaults to `lc0` on PATH)
#   LC0_BACKEND : lc0 backend (empty = lc0 default, cuda-auto)
#   LC0_BACKEND_OPTS : lc0 --backend-opts (default max_batch=8: shrinks each
#                 process's GPU buffers, sized for batch 1024 by default,
#                 so 64 engine processes fit on a 40GB A100; we evaluate
#                 batch 1 only. Set to "none" to disable.)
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

LC0_BACKEND_OPTS="${LC0_BACKEND_OPTS:-max_batch=8}"
BACKEND_OPTS_ARG=""
if [ "${LC0_BACKEND_OPTS}" != "none" ]; then
    BACKEND_OPTS_ARG="--backend-opts ${LC0_BACKEND_OPTS}"
fi

# Job-array sharding: submit with `--array=0-23` and `--export=...,N_SHARDS=24`.
# Each array task runs a balanced slice of puzzles and writes
# results/frontier_full_shard<id>.json; plot_frontier.py merges them.
python frontier_experiment.py \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --repeats 1 \
    --n-shards "${N_SHARDS:-1}" \
    --shard-id "${SLURM_ARRAY_TASK_ID:-0}" \
    --lc0-path "${LC0_PATH:-lc0}" \
    ${BACKEND_ARG} \
    ${BACKEND_OPTS_ARG} \
    --out results/frontier_full.json \
    ${EXTRA_ARGS}
