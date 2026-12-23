#!/bin/bash
#SBATCH --job-name=rooted4d-e121
#SBATCH --account=bhio-delta-cpu
#SBATCH --partition=cpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120g
#SBATCH --time=00:59:00
#SBATCH --output=%x_%j.out
# E121: the six-sample image-channel study with and without the session-gauge correction.
# Submit from a folder holding head/ (this repository's tree) and september/ (rooted4d/ at
# commit 984d99e). One core per fit; finished fits are kept, so a second submission resumes.
set -euo pipefail
W="$PWD"; cd "$W/head"
source /work/nvme/bhio/avu2/Rooted4D/code/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export R4D_COMMIT="$(cat COMMIT)"
D=Codes/scripts/experiments/e121_image_channel_gauge.py
PYTHONPATH="$W/head/Codes" python $D run "$W/rows" 42 & a=$!
PYTHONPATH="$W/september" R4D_GAUGES=raw R4D_COMMIT=984d99e python $D run "$W/rows_september" 22 & b=$!
wait $a; wait $b
PYTHONPATH="$W/head/Codes" python $D analyze "$W/rows" "$W/rows_september"
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
