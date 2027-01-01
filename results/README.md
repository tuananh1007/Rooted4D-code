# Results

Per-sample scores and analysis reports behind the paper's tables.
`Codes/scripts/experiments/main_table.py` recomputes Tables 2 and 3 from them;
their rows are in `benchmark/E100/rows/`, `E115/rows/`, `E116/rows/`,
`E119/rows/` and `E126/rows/`. Some other studies keep only their reports.
One of these is the intervention study: `benchmark/E92/E92_late_fusion_gap.json`
(late fusion's attachment gap at each intervention level, descriptive) was
computed by `late_fusion_gap.py` beside it from per-sample rows that are not
in this repository.

| Path | Contents |
|---|---|
| `benchmark/ENN/` | one folder per study: per-sample rows, the study's report, job logs and provenance |
| `benchmark/ENN_*.json` | reports of earlier studies that wrote a single file |
| `benchmark/stage_c/`, `benchmark/uniformity/` | the real-shape studies and the component studies |
| `benchmark/*_session_subspace_*.npz` | session-variation subspaces measured on MITEA (CC BY-NC-SA; see `benchmark/SESSION_SUBSPACES.md`) |
| `<Slurm job id>[_name]/` | early studies (preliminary configuration, segmenters, external methods), filed by the job that produced them |

## File types

- **Rows** (`*.jsonl`): one JSON object per test sample. It holds each
  method's held-out CMR and TEE errors (median and 95th percentile),
  attachment gap, rotation, translation and phase-map error.
- **Reports** (`ENN_*.json`): a study's analysis of its rows: medians, paired
  differences with bootstrap intervals, and the outcome of each decision rule
  fixed before the run.
- **Provenance** (`PROVENANCE_<job>.txt`, `ENVIRONMENT_*.txt`): the code
  commit, the operating system and CPU, the Python and NumPy versions, and the
  BLAS build of each job.

The commits named in provenance files belong to the authors' development
repository. This repository holds snapshots of it, and each snapshot's commit
message names the development commit it was made from.

Two descriptive results of 28 December 2026 sit beside their studies, each with
the script that computed it: `benchmark/E116/session_ring_difference.json` (the
ring difference between Rooted4D's two session geometries) and
`benchmark/E117/mitea_weight_sensitivity.json` (the MITEA study at the main
configuration's weights).

The post hoc results that followed an external review the same day are in
`benchmark/E127/` (the residual field on the global-basis joint fit, the direct
test of the two shape spaces' joint-fitting costs, and the conditioning of the
two bases), `benchmark/E128/` (composites with nonplanar annuli, with per-sample
test rows), `benchmark/E129/` (the structured space's modes divided again on
those composites) and `benchmark/E117/displacement_transfer.json` (the MITEA study's
baseline without a shape model).

`benchmark/E130/` (29 December 2026, post hoc, from stored fits) scores Rooted4D and
late fusion against two reference anatomies, the session-free one and the CMR
session's. Rooted4D's lower whole-anatomy and leaflet-to-apex errors are not
detectable without simulated session change. The folder also compares 18 with 12
ring modes on the nonplanar composites. `session_interaction.json` (31 December
2026, exploratory) tests directly whether the gains over late fusion differ with
and without session change, and whether the structured space's advantage over the
global basis differs between nonplanar and clocked planar composites.
