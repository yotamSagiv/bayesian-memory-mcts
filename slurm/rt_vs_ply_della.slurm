#!/bin/bash
#SBATCH --job-name=bmm-rt-replay
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:59:00
#SBATCH --output=logs/%x-%j.out

# Synthetic-memory RT-vs-ply replay. GPU node for the same reason as the
# frontier job: lc0 is linked against CUDA 12, which only exists on della's
# GPU nodes. All worker processes share the one card (~500MB floor per lc0
# process). Submit from the checkout dir so logs/ resolves correctly.
#
# Required --export vars:
#   PROJECT_DIR : absolute path to the bayesian-memory-mcts checkout on della
#   CONDA_ENV   : conda env with bulletchess + numpy
#   REPLAY_CSV  : path to rt_replay.csv
#   LC0_PATH    : path to the lc0 binary (defaults to `lc0` on PATH)
#   LC0_BACKEND : lc0 backend (empty = lc0 default, cuda-auto)
#   LC0_BACKEND_OPTS : lc0 --backend-opts (default max_batch=8; "none" disables)
#   EXTRA_ARGS  : optional rt_vs_ply.py flags, e.g. "--limit 5 --ply-stride 3"
#                 or "--n0 3000 --tau 4"
#
# Job-array sharding: submit with `--array=0-7` and `--export=...,N_SHARDS=8`.
# Each array task runs a round-robin slice of games and writes
# results/rt_vs_ply_shard<id>.json; concat the shards afterwards. Without
# --array it runs the whole set as a single shard.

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

python rt_vs_ply.py \
    --replay "${REPLAY_CSV}" \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --n-shards "${N_SHARDS:-1}" \
    --shard-id "${SLURM_ARRAY_TASK_ID:-0}" \
    --lc0-path "${LC0_PATH:-lc0}" \
    ${BACKEND_ARG} \
    ${BACKEND_OPTS_ARG} \
    --out results/rt_vs_ply.json \
    ${EXTRA_ARGS}
