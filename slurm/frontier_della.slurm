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
module load cudatoolkit/12.8
module load anaconda3/2023.3
conda activate "${CONDA_ENV}"

# The lc0 build is CUDA-linked; it needs the CUDA runtime libs on the
# library path to *load*, even with a CPU backend. CPU nodes may lack
# /usr/local/cuda, so also point at the conda env's bundled NVIDIA libs
# (pip nvidia-*-cu12 packages) and the env lib dir.
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
for d in "${CONDA_PREFIX}"/lib/python*/site-packages/nvidia/*/lib; do
    [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH}"
done
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"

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
