#!/bin/bash
# E123 (stress test), E124 (field width), E125 (GPMM fusion with timing re-estimated):
# post hoc protocols of 23 December 2026 in Docs/. Submit from the root of a synced tree
# (sync_to_delta.sh <host> <tree>), one job per experiment:
#   sbatch --export=ALL,R4D_EXPERIMENT=e123 Codes/scripts/delta/submit_e123_e125.sbatch
#   sbatch --export=ALL,R4D_EXPERIMENT=e124 ...      sbatch --export=ALL,R4D_EXPERIMENT=e125 ...
# R4D_EXPERIMENT=e126 widens the grid of E125's control (protocol of the same date); it needs
# E125's rows and reports, and runs its own two-sample code-path check first.
# R4D_EXPERIMENT=smoke runs the full test suite and each driver's code-path check
# (two samples, separate output directories, nothing that E123 to E125 report).
# Each experiment chains its stages, so no stage needs a second sync.
#SBATCH --job-name=rooted4d-posthoc
#SBATCH --account=bhio-delta-cpu
#SBATCH --partition=cpu-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96g
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
: "${R4D_EXPERIMENT:?set R4D_EXPERIMENT to smoke, e123, e124, e125 or e126}"
NVME="/work/nvme/bhio/avu2/Rooted4D"
HDD_DATA="/work/hdd/bhio/avu2/Rooted4D/data"
cd "${SLURM_SUBMIT_DIR}"; mkdir -p logs
[ -f PROVENANCE.txt ] || { echo "not a synced tree: no PROVENANCE.txt"; exit 1; }
if [ -e data ] && [ ! -L data ]; then echo "data is not a symlink, refusing"; exit 1; fi
if [ ! -L data ] || [ "$(readlink data)" != "${HDD_DATA}" ]; then ln -sfT "${HDD_DATA}" data; fi
source "${NVME}/code/.venv/bin/activate"
export PYTHONPATH="${PWD}/Codes:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export R4D_WORKERS="${R4D_WORKERS:-30}"
grep -E '^(commit|dirty)=' PROVENANCE.txt
if grep -q '^dirty=yes' PROVENANCE.txt; then echo "refusing: dirty tree"; exit 1; fi
python --version

export R4D_RESULTS="${NVME}/results"
export R4D_E119_OUT="${NVME}/results/e119"
export R4D_E123_OUT="${NVME}/results/e123" R4D_E124_OUT="${NVME}/results/e124" R4D_E125_OUT="${NVME}/results/e125"
export R4D_E126_OUT="${NVME}/results/e126"
for f in "${R4D_RESULTS}/e100/v4n96o/TEST_DONE" "${R4D_RESULTS}/e100/v3n96o/TEST_DONE" \
         "${R4D_RESULTS}/e115/test/index.json" "${R4D_RESULTS}/e115/val/index.json" \
         "${R4D_RESULTS}/e116/test/index.json" "${R4D_E119_OUT}/test/v4n96o.json"; do
  [ -e "$f" ] || { echo "missing required input: $f"; exit 1; }
done
mkdir -p "${R4D_E123_OUT}" "${R4D_E124_OUT}" "${R4D_E125_OUT}" "${R4D_E126_OUT}"
E="Codes/scripts/experiments"
TESTS="tests.test_stress_variants tests.test_recent_fusion tests.test_residual_field tests.test_late_fusion_field tests.test_families"

e123() { python -u "${E}/e123_stress_test.py" build
         python -u "${E}/e123_stress_test.py" run
         python -u "${E}/e123_stress_test.py" analyze; }
e124() { python -u "${E}/e124_field_width.py" run val
         python -u "${E}/e124_field_width.py" analyze val
         python -u "${E}/e124_field_width.py" run test
         python -u "${E}/e124_field_width.py" analyze test; }
e125() { python -u "${E}/e125_gpmm_timing.py" run val
         python -u "${E}/e125_gpmm_timing.py" analyze val
         python -u "${E}/e125_gpmm_timing.py" run test
         python -u "${E}/e125_gpmm_timing.py" analyze test; }

e126() { [ -f results/benchmark/E125/E125_val.json ] || { echo "missing E125's reports"; exit 1; }
         R4D_E126_SMOKE=1 python -u "${E}/e126_gpmm_grid.py" run val
         python -u "${E}/e126_gpmm_grid.py" run val
         python -u "${E}/e126_gpmm_grid.py" analyze val
         python -u "${E}/e126_gpmm_grid.py" run test
         python -u "${E}/e126_gpmm_grid.py" analyze test; }

case "${R4D_EXPERIMENT}" in
  smoke)
    echo "### full suite"
    python -m unittest discover -s Codes/tests -q > "logs/posthoc_tests_${SLURM_JOB_ID}.log" 2>&1 || {
      echo "tests failed"; tail -30 "logs/posthoc_tests_${SLURM_JOB_ID}.log"; exit 1; }
    tail -3 "logs/posthoc_tests_${SLURM_JOB_ID}.log"
    export R4D_E123_SMOKE=1 R4D_E124_SMOKE=1 R4D_E125_SMOKE=1
    export R4D_E123_REPORTS="${R4D_E123_OUT}/smoke_reports"
    echo "### E123 build and code-path check"
    python -u "${E}/e123_stress_test.py" build
    python -u "${E}/e123_stress_test.py" run
    echo "### E124 code-path check"; python -u "${E}/e124_field_width.py" run val
    echo "### E125 code-path check"; python -u "${E}/e125_gpmm_timing.py" run val ;;
  e123|e124|e125|e126)
    echo "### unit tests"
    (cd Codes && python -m unittest ${TESTS} -q 2>&1 | tail -3)
    mkdir -p "results/benchmark/${R4D_EXPERIMENT^^}"
    "${R4D_EXPERIMENT}"
    cp -f PROVENANCE.txt "results/benchmark/${R4D_EXPERIMENT^^}/PROVENANCE_${SLURM_JOB_ID}.txt" ;;
  *) echo "unknown experiment ${R4D_EXPERIMENT}"; exit 1 ;;
esac
echo "finished ${R4D_EXPERIMENT} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
