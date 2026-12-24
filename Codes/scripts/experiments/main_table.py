"""Tables 2 and 3 of the paper, recomputed from the stored per-sample test rows.

    python Codes/scripts/experiments/main_table.py              # Tables 2 and 3, realistic-session benchmark
    python Codes/scripts/experiments/main_table.py v3n96o       # the same rows on the small-session benchmark

Runs in seconds and needs no data. Table 2 compares the fusion methods, and
Table 3 adds the residual field to late fusion and to Rooted4D. Rooted4D is the
joint fit. "+ shared field" adds one residual field shared by the two sessions
(the main configuration's field, the variant specified in advance), and
"+ per-modality field" adds one field per modality.

Every median is recomputed from the per-sample rows in
``results/benchmark/<study>/rows/<benchmark>_test/``:
- E100: late fusion and Rooted4D;
- E115: late fusion + BCPD and GPMM fusion;
- E126: GPMM fusion with registered timing, the post hoc control of Table 2;
- E116: Rooted4D with either field;
- E119: late fusion with either field.
E116, E119 and E126 store, for each sample, the fit and the scores of each
setting they evaluated; a named variant is that fit with the scores of the
setting selected on validation (``E116_val.json``, ``E119_val.json``,
``E126_val.json``), as the studies build it. Each median is checked against its
study's report (``E116_test.json`` holds every arm except late fusion's field
rows, which are in ``E119_test.json``, and the control, which is in
``E126_test.json``), the rows both reports contain are checked to agree, and
Rooted4D + shared field is checked sample by sample against
``E116/reference_rows/``, the rows that ``reproduce_rooted4d_main.py compare``
checks a rerun against. On the realistic-session benchmark, every cell is also
checked against the value printed in the paper.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path("results/benchmark")
COLUMNS = (("heldout_cmr_mm", "CMR (mm)", "%.2f"), ("heldout_tee_mm", "TEE (mm)", "%.2f"),
           ("attachment_residual_mm", "Gap (mm)", "%.2f"), ("phase_map_cycles", "Phase (cyc.)", "%.3f"),
           ("rotation_deg", "Rot. (deg)", "%.2f"))
#: The arm under which E116 and E119 store a sample's fit and its per-setting scores.
FIELD_ARM = {"E116": "R4D+GP", "E119": "LF+field", "E126": "GPMM-G/retimed"}
#: The control's name in E126's test report (its rows hold two settings of one arm).
CONTROL, CONTROL_IN_REPORT = "GPMM-G/retimed", "GPMM-G/retimed-wide"
# (label, arm in the reports, study whose rows hold it)
TABLE_2 = (("Late fusion", "S/late_fusion_trajectory", "E100"),
           ("Late fusion + BCPD", "LF+BCPD", "E115"),
           ("GPMM fusion", "GPMM-G", "E115"),
           ("GPMM fusion, registered timing", CONTROL, "E126"),
           ("Rooted4D", "S/joint", "E100"))
TABLE_3 = (("Late fusion", "S/late_fusion_trajectory", "E100"),
           ("Late fusion + per-modality field", "LF+GP-session", "E119"),
           ("Late fusion + shared field", "LF+GP", "E119"),
           ("Rooted4D", "S/joint", "E100"),
           ("Rooted4D + per-modality field", "R4D+GP-session", "E116"),
           ("Rooted4D + shared field", "R4D+GP", "E116"))
# Tables 2 and 3 as printed in the paper (realistic-session benchmark).
PRINTED = {"Late fusion": ("1.11", "1.68", "2.08", "0.013", "2.39"),
           "Late fusion + BCPD": ("1.11", "1.83", "1.87", "0.013", "2.39"),
           "GPMM fusion": ("0.95", "1.64", "0", "0.053", "3.71"),
           "GPMM fusion, registered timing": ("0.78", "1.33", "0", "0.011", "3.58"),
           "Rooted4D": ("1.11", "1.66", "0", "0.008", "1.77"),
           "Late fusion + per-modality field": ("0.63", "1.06", "2.37", "0.013", "2.39"),
           "Late fusion + shared field": ("0.73", "1.15", "2.08", "0.013", "2.39"),
           "Rooted4D + per-modality field": ("0.63", "1.05", "0", "0.008", "1.77"),
           "Rooted4D + shared field": ("0.73", "1.09", "0", "0.008", "1.77")}


def _reports(benchmark: str) -> dict[str, dict]:
    e116 = json.loads((RESULTS / "E116/E116_test.json").read_text())["benchmarks"][f"{benchmark}/full"]["medians"]
    e119 = json.loads((RESULTS / "E119/E119_test.json").read_text())["sets"][benchmark]["medians"]
    e126 = json.loads((RESULTS / "E126/E126_test.json").read_text())["benchmarks"][benchmark]["medians"]
    return {"E116": e116, "E119": e119, "E126": {CONTROL: e126[CONTROL_IN_REPORT]}}


def _records(study: str, benchmark: str) -> list[dict]:
    shards = sorted((RESULTS / study / "rows" / f"{benchmark}_test").glob("shard_*.jsonl"))
    records = [json.loads(line) for shard in shards for line in shard.read_text().splitlines() if line.strip()]
    if not records:
        raise SystemExit(f"no stored rows for {study} on {benchmark}")
    return records


def _name(config) -> str:
    if len(config) == 3:                          # GPMM fusion: (scale, width, noise)
        return ",".join(f"{float(value):g}" for value in config)
    sharing, static, dynamic, width = config
    return f"{sharing}/{float(static):g},{float(dynamic):g},{float(width):g}"


def _outcomes(study: str, arm: str, benchmark: str) -> list[dict]:
    """Each sample's outcome for one arm, built as the study builds it."""

    records = _records(study, benchmark)
    if study not in FIELD_ARM:
        return [dict(record["variants"][arm], sample=record["sample"]) for record in records]
    selection = json.loads((RESULTS / study / f"{study}_val.json").read_text())["selection"][benchmark]
    selected = _name(selection if study == "E126" else selection[arm])
    out = []
    for record in records:
        fit = record["variants"][FIELD_ARM[study]]
        merged = dict(fit, **fit["extras"]["by_config"][selected], sample=record["sample"])
        merged["succeeded"] = bool(fit.get("extras")) and all(
            merged.get(k) is not None and np.isfinite(merged[k]) for k in ("heldout_cmr_mm", "heldout_tee_mm"))
        out.append(merged)
    return out


def _medians(outcomes: list[dict]) -> dict:
    kept = [o for o in outcomes if o.get("succeeded", True)]
    return {key: float(np.median([o[key] for o in kept])) for key, _, _ in COLUMNS}


def _same(a: dict, b: dict) -> bool:
    return all(np.isclose(a[key], b[key], rtol=0, atol=1e-9) for key, _, _ in COLUMNS)


def _cell(value: float, key: str, fmt: str) -> str:
    return "0" if key == "attachment_residual_mm" and value == 0.0 else fmt % value


def _reference_check(benchmark: str) -> bool:
    """Rooted4D + shared field from E116's rows equals its reference rows, sample by sample."""

    built = {o["sample"]: o for o in _outcomes("E116", "R4D+GP", benchmark)}
    path = RESULTS / "E116/reference_rows" / f"{benchmark}_full.jsonl"
    reference = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    same = len(reference) == len(built) and all(
        row["sample"] in built and all(np.isclose(built[row["sample"]][key], row["R4D+GP"][key], rtol=0, atol=1e-9)
                                       for key, _, _ in COLUMNS)
        for row in reference)
    print(f"Rooted4D + shared field: {len(reference)} reference rows, "
          f"{'equal to' if same else 'DIFFERENT FROM'} the rows built from E116\n")
    return not same


def _table(title: str, rows, reports: dict, benchmark: str) -> bool:
    print(f"{title}: medians over the test samples\n")
    print("%-34s" % "Method" + "".join("%14s" % label for _, label, _ in COLUMNS) + "   source")
    failed = False
    for label, arm, study in rows:
        outcomes = _outcomes(study, arm, benchmark)
        medians = _medians(outcomes)
        report = study if study in ("E119", "E126") else "E116"
        agree = _same(medians, reports[report][arm])
        failed |= not agree
        note = f"{len(outcomes)} {study} rows, {'equal to' if agree else 'DIFFER FROM'} the {report} report"
        cells = [_cell(medians[key], key, fmt) for key, _, fmt in COLUMNS]
        if benchmark == "v4n96o":
            same = tuple(cells) == PRINTED[label]
            failed |= not same
            note += ", as printed" if same else f", PRINTED {PRINTED[label]}"
        print("%-34s" % label + "".join("%14s" % c for c in cells) + "   " + note)
    print()
    return failed


def main(argv: list[str]) -> int:
    benchmark = argv[0] if argv else "v4n96o"
    reports = _reports(benchmark)
    failed = False
    for arm in sorted(set(reports["E116"]) & set(reports["E119"])):   # E126 shares no arm with them
        if not _same(reports["E116"][arm], reports["E119"][arm]):
            print(f"{arm}: the E116 and E119 reports DIFFER")
            failed = True
    if benchmark == "v4n96o":
        titles = ("Table 2, realistic-session benchmark", "Table 3, realistic-session benchmark")
    else:
        titles = (f"Table 2's rows, {benchmark}", f"Table 3's rows, {benchmark}")
    failed |= _table(titles[0], TABLE_2, reports, benchmark)
    failed |= _table(titles[1], TABLE_3, reports, benchmark)
    failed |= _reference_check(benchmark)
    print("passed" if not failed else "FAILED")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
