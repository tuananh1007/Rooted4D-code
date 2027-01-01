# Reproducing the experiments

`README.md` has the quick start: install, the tests, Tables 2 and 3 recomputed
from the stored results, and a rerun of Rooted4D on their benchmark. This file
covers the rest. Every command runs from the repository root, with the
environment from `README.md`:

```bash
export PYTHONPATH=Codes OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The image-evidence studies, the segmenters and the neural comparison methods
also need PyTorch. Use the CPU build: every fit in the paper ran on CPU.

## 1. Data

| Source | Used for | Place under |
|---|---|---|
| ACDC | chamber donors, CMR segmenter | `data/raw/acdc/` |
| MVSeg2023 | valve donors, valve segmenter | `data/raw/mvseg2023/` |
| MITEA | the real same-patient study | `data/raw/mitea/` |

- **Checking a download.** `data/manifests/` records the content hash of the
  ACDC and MVSeg2023 archives as filed, and
  `python -m rooted4d.data.cli validate <key> --root data/raw/<key>` checks a
  source's file layout.
- **Access routes.** `datasets/DATASETS.md` lists where each source is
  obtained.

## 2. Donor pool and benchmarks

The donor pool fits real chambers (ACDC) and valves (MVSeg2023) to the shared
topology. Every benchmark is then generated from it by one configuration.
Generation refuses an existing output directory and writes an audit of the
splits:

```bash
python Codes/scripts/build_donor_pool.py --acdc-root data/raw/acdc --mvseg-root data/raw/mvseg2023 \
  --output data/derived/donors_v3_n96 --n-annulus 96 --n-angles 96 --valve-annulus 96
python -m rooted4d.synthetic.dataset_cli generate --config Codes/configs/e100/<key>.yaml --output data/derived/e100-<key>
python -m rooted4d.synthetic.dataset_cli audit --root data/derived/e100-<key>
```

| Benchmark | `<key>` |
|---|---|
| realistic-session (primary, Tables 2 and 3) | `v4n96o` |
| small-session | `v3n96o` |
| five further donor partitions of each | `v4n96os1` … `v4n96os5`, `v3n96os1` … `v3n96os5` |
| 48 ring nodes | `v4n48o`, `v3n48o` |
| generator interventions | the files in `Codes/configs/e100/e92/` |
| richer procedural instance, clocked composites | `Codes/configs/e102/v3or.yaml`, `Codes/configs/e108/v4n96a.yaml`, `v3n96a.yaml` |

- **Clocked composites need their own pool.** `python Codes/scripts/experiments/e108_clocked_composites.py pool`
  writes `data/derived/donors_v3_n96a`. Run it before generating `v4n96a` or `v3n96a`; E128's `build` and
  `representation_floor.py` read it too.
- **Session change.** The realistic-session benchmarks draw their session
  change from subspaces measured on MITEA, which are included
  (`results/benchmark/SESSION_SUBSPACES.md`).
- **Determinism.** A regeneration on a second machine differed from the
  original by at most 5.7 × 10⁻¹⁴ in any stored value.
- **Checking a regenerated benchmark.** `reproduce_rooted4d_main.py
  check-data` reports whether a benchmark is byte-identical to the one in the
  paper. A regeneration that differs only in the last digits fails that
  check. In that case `compare`, whose tolerance is 0.005 mm per value,
  decides.
- **Exact jobs.** `Codes/scripts/delta/submit_build_v3_n96.sbatch` and
  `submit_e100_build.sbatch` built and checked the pool and the benchmarks.

## 3. The main configuration

`Codes/configs/rooted4d_main.json` holds the main configuration as reported
(Rooted4D's joint fit followed by the shared residual field), per benchmark:
- the solver settings and model recipe;
- the residual field's setting;
- the dataset fingerprints;
- the per-sample reference rows of the reported test run.

```bash
python Codes/scripts/experiments/reproduce_rooted4d_main.py check-data
R4D_WORKERS=30 python Codes/scripts/experiments/reproduce_rooted4d_main.py run out
python Codes/scripts/experiments/reproduce_rooted4d_main.py compare out out/report.json
```

- **What it covers.** This reruns the main configuration on all six reported
  test sets.
- **Pass rule.** Every value within 0.005 mm of the reference, a median
  difference of at most 10⁻⁶ mm, and medians equal at reporting precision.
- **The recorded run.** On the recorded environment
  (`results/benchmark/E116/ENVIRONMENT_delta.txt`), one BLAS thread reproduced
  every value exactly: `results/benchmark/E116/REPRODUCTION_23148536.json`.
- **In code.** `rooted4d.inference.residual_field.fit_rooted4d_with_field`
  returns the joint fit and its residual field.

## 4. The other studies

Each study has three parts:
- **Driver:** `Codes/scripts/experiments/eNN_*.py`, whose docstring lists its
  commands (usually `run`, then `analyze`, which writes the report).
- **Slurm job:** `Codes/scripts/delta/submit_eNN*.sbatch`, the exact job that
  ran it.
- **Results:** the rows and report in `results/benchmark/ENN/`, or for early
  studies in `results/<Slurm job id>/`.

The studies behind the main-text tables:

| Table | Study | Start from |
|---|---|---|
| 1, shape spaces | E100 (the structured and global spaces in joint fits); three post hoc rows from E127 (residual field on both), E128 (nonplanar rings) and E129 (18 ring modes) | the E100 chain of Table 2; `e100_manuscript_tables.py` prints the first row from its reports; the post hoc studies are listed below |
| 2, fusion | E100 (Rooted4D, late fusion, the other comparisons), E115 (BCPD, GPMM), E125 and E126 (GPMM fusion with registered timing, a post hoc control) | `submit_chain.sbatch` with `R4D_CHAIN_SCRIPT=Codes/scripts/experiments/e100_rebuild.py` and `R4D_KEY=<key>`, then `submit_e115.sbatch`, then `submit_e123_e125.sbatch` with `R4D_EXPERIMENT=e125` and again with `e126` |
| 3, residual field | E116 (Rooted4D with either field), E119 (late fusion with either field) | `submit_e116.sbatch`, then `submit_e119.sbatch` |
| 4, real ACDC chamber | E36 (Rooted4D), E37–E39 (GHDHeart), E43–E49 (TetHeart) | `e36_image_input_chamber.py`; `submit_ghdheart*.sbatch`, then `e39_ghdheart_comparison.py`; `submit_tetheart_*.sbatch`, then `e49c_tetheart_comparison.py` |
| 5, MITEA | E99, E117 | `e99_mitea_segmenter.py`, `e99_mitea_fusion.py`, `e117_mitea_field.py`; the row without a shape model: `results/benchmark/E117/displacement_transfer.py` |

The chamber–valve measurements (Supplementary Table S13) come from E90
(`e90_relational.py`).

Three post hoc controls were added after the other results were known, each
with its design fixed before its fits. They run from `submit_e123_e125.sbatch` with
`R4D_EXPERIMENT` set to the study:

| Supplement | Study | Driver |
|---|---|---|
| S14.2, motion outside the fitted temporal order and correlated noise | E123 | `e123_stress_test.py` (the variants are built by `Codes/rooted4d/synthetic/stress.py`) |
| S2.4, residual-field widths below 5 mm | E124 | `e124_field_width.py` |
| S2.3, GPMM fusion with registered timing | E125 (first grid), E126 (widened grid; the row in Table 2) | `e125_gpmm_timing.py`, `e126_gpmm_grid.py` |

Their reports are in `results/benchmark/E123/` to `E126/`; E126 also keeps
its per-sample test rows.

Late fusion's attachment gap at each level of the intervention study
(Supplementary Section S14.1) is in
`results/benchmark/E92/E92_late_fusion_gap.json`. It is descriptive: the gap
was not among that study's endpoints. `late_fusion_gap.py` in the same folder
computed it from the study's per-sample rows on the 96-node
realistic-session benchmark; those rows are not in this repository.

Two further descriptive results were added on 28 December 2026, after the test
results were known; neither selects a setting. Both scripts run from the
repository root and check themselves against the stored results.

- `results/benchmark/E116/session_ring_difference.json`: how far apart the
  rings of Rooted4D's two session geometries are, for the joint fit and with
  each residual field. The attachment gap in Tables 2 and 3 is measured inside
  one session's geometry. `session_ring_difference.py` in the same folder needs
  the two benchmarks.
- `results/benchmark/E117/mitea_weight_sensitivity.json`: the MITEA
  missing-frame study at the main configuration's prior weights.
  `mitea_weight_sensitivity.py` in the same folder needs MITEA, the outputs of
  E99 and E117, and the E100 result directory (`R4D_RESULTS`).

Further post hoc results of 28 December 2026 followed an external review. All
were decided on after every other test result was known. The designs of E127 and
E128 were fixed before their fits, and so was E129's, which was written after
E128's result. E130 was added on 29 December 2026 after two further reviews. It
scores stored fits, repeats only the fit of E126's GPMM control, and had its
reading rules written before its numbers.

| Supplement | Study | Start from |
|---|---|---|
| S2.6, the difference between the two spaces' joint-fitting costs | E127 | `e127_global_field.py interaction` (from the stored rows of E100 and E108) |
| S2.6, the residual field on the global-basis joint fit | E127 | `e127_global_field.py` |
| S1, how far each basis moves the ring | E127 | `results/benchmark/E127/boundary_conditioning.py` |
| S18.3, composites with nonplanar annuli | E128 | `e128_nonplanar_annulus.py`: `build` and `run` for `v4n96p` and `v3n96p`, then `analyze` |
| S18.3, the structured space's modes divided again on nonplanar rings | E129 | `e129_nonplanar_allocation.py`: `run` for both benchmarks, then `analyze`; it reads E128's selections and test rows from `results/benchmark/E128/` |
| S2.5 (Table S14), Rooted4D against late fusion for two reference anatomies; S18.3, 18 against 12 ring modes | E130 | `e130_whole_anatomy.py`: `anatomy` and `distances` read the stored fits of E100 and E92 and need the benchmarks; `modes` needs only `results/benchmark/E128/` and `E129/` |
| S2.5 and S18.3, direct tests of whether the gains differ with session change and with nonplanar rings (exploratory) | E130 | `results/benchmark/E130/session_interaction.py` (from the stored records of E108, E128 and E130) |
| S18.3, what each shape space can represent, without any fit | E128 | `results/benchmark/E128/representation_floor.py` |
| Table 5 and S2.7, copying the other modality's displacement | E117 | `results/benchmark/E117/displacement_transfer.py` |

One expectation of E128 failed on both benchmarks: with nonplanar annuli, the
structured space is not detectably more accurate than the global basis in joint
fits. Its lower joint-fitting cost holds. In E129, validation gives 18 instead of
12 modes to the ring, and the advantage returns.
`results/benchmark/E128/E128_test.json` and `results/benchmark/E129/E129_test.json`
record each expectation's outcome.

In E130, Rooted4D's lower whole-anatomy error and lower leaflet-to-apex errors
against late fusion are not detectable without simulated session change. The
paper therefore states the leaflet-to-apex gain for realistic session change and
reports the whole-anatomy error only in the supplement.

`results/benchmark/E130/session_interaction.py` was written on 31 December 2026
after another review. It tests the differences directly, with unadjusted
intervals: the leaflet-to-apex gains are larger with session change than without
it, and the structured space's advantage over the global basis is smaller on
nonplanar than on clocked planar composites. It needs only numpy.

- **Order.** Later studies read the fits of earlier ones from a results root
  (`R4D_RESULTS` or `R4D_E88_OUT`). Run the main chain on a benchmark before
  the studies that use its fits.
- **Selection and test.** The chain selects settings on validation and then
  evaluates once on test.

## 5. Running on a cluster

The large studies ran on NCSA Delta, on AMD EPYC 7763 CPU nodes.
- **Paths.** The Slurm scripts use that cluster's paths (`/work/nvme/...` for
  code and results, `/work/hdd/...` for data); change them for another
  cluster.
- **Resuming.** The benchmark runner skips samples already in its output, so
  an interrupted job can be resubmitted.
- **Split runs.** The image-study rerun ran as separate parts. Each part
  records the digest of its starting fit, and the merge refuses parts that
  started differently.

Comments, run specifications and stored reports mention notes under `Docs/`.
Those are the authors' internal protocol notes and are not part of this
repository.
