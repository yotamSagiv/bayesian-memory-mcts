#!/bin/bash
#SBATCH --job-name=bmm-greedy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x-%j.out

# Greedy 1-ply baseline over the puzzle suite (the "evaluator alone" reference
# line on the frontier figure). GPU node because lc0 is CUDA-12-linked. Cheap:
# one WDL eval per legal move per puzzle, mostly cache hits after the sweep.
# Submit from the checkout dir so logs/ resolves correctly.
#
# Required --export vars:
#   PROJECT_DIR : absolute path to the bayesian-memory-mcts checkout on della
#   CONDA_ENV   : conda env with bulletchess + numpy
#   LC0_PATH    : path to the lc0 binary (defaults to `lc0` on PATH)
#   LC0_BACKEND_OPTS : lc0 --backend-opts (default max_batch=8; "none" disables)

module purge
module load cudatoolkit/12.8
module load anaconda3/2023.3
conda activate "${CONDA_ENV}"

cd "${PROJECT_DIR}"
mkdir -p logs results

LC0_BACKEND_OPTS="${LC0_BACKEND_OPTS:-max_batch=8}"
BACKEND_OPTS_ARG=""
if [ "${LC0_BACKEND_OPTS}" != "none" ]; then
    BACKEND_OPTS_ARG="--backend-opts ${LC0_BACKEND_OPTS}"
fi

python greedy_baseline.py \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --lc0-path "${LC0_PATH:-lc0}" \
    ${BACKEND_OPTS_ARG} \
    --out results/greedy.json
