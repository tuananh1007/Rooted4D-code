"""E126: a wider grid for GPMM fusion with registered timing (E125's control).

Protocol: ``Docs/E126_GPMM_GRID_PROTOCOL_2026-12-23.md`` (post hoc, a second step
after E125's test results were known; written before any E126 fit). E125
selected its control at the upper scale edge of E115's grid on both primaries,
with the validation score still falling. Here the scales go up to 64 mm and the
widths down to 1.25 mm, the range the residual field's own grid covers. Only
the settings E125 did not score are fitted; E125's stored validation rows
supply the rest. Test is scored once, and only on a primary whose selection
changes.

    R4D_RESULTS=<results root> R4D_E125_OUT=<dir> R4D_E126_OUT=<dir> python e126_gpmm_grid.py run val
    python e126_gpmm_grid.py analyze val    -> results/benchmark/E126/E126_val.json
    ... run test ; analyze test             -> results/benchmark/E126/E126_test.json

``R4D_E126_SMOKE=1`` runs two validation samples with two new settings into a
separate directory, as a code-path check.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = "Docs/E126_GPMM_GRID_PROTOCOL_2026-12-23.md"
REPORTS = Path(os.environ.get("R4D_E126_REPORTS", "results/benchmark/E126"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E125 = _load("e125_gpmm_timing")
E115, E116 = E125.E115, E125.E116
KEYS = E125.KEYS
RETIMED, STORED = E125.RETIMED, E125.STORED          # E125's control; E115's GPMM fusion
WIDE = "GPMM-G/retimed-wide"                          # the control selected on the extended grid
ROOTED, LATE, FIELD = E125.ROOTED, E125.LATE, E125.FIELD
POSE_KEYS = E125.POSE_KEYS
SCALES = E115.SCALES + (16.0, 32.0, 64.0)
WIDTHS = (1.25, 2.5) + E115.WIDTHS
NOISES = E115.NOISES
FIRST_GRID = [[float(v) for v in c] for c in E115.GPMM_GRID]
FULL_GRID = [[0.0, 0.0, n] for n in NOISES] + [list(c) for c in itertools.product(SCALES, WIDTHS, NOISES)]
NEW_GRID = [c for c in FULL_GRID if c not in FIRST_GRID]
_name = E125._name


def _smoke() -> bool:
    return os.environ.get("R4D_E126_SMOKE") == "1"


def _out() -> Path:
    return Path(os.environ["R4D_E126_OUT"]) / ("smoke" if _smoke() else "")


def first_selection(key: str) -> list:
    """The setting E125 selected for its control on this primary."""

    return json.loads((E125.REPORTS / "E125_val.json").read_text())["selection"][key]


def _val_report() -> dict:
    report = json.loads((REPORTS / "E126_val.json").read_text())
    if not report["check"]["passed"]:
        raise SystemExit("the validation checks did not pass")
    return report


def changed_keys() -> list:
    report = _val_report()
    return [key for key in KEYS if report["changed"][key]]


def spec(key: str, split: str) -> dict:
    """E125's selected setting comes first in both splits, as the code check."""

    frozen, directory = E116._frozen(key)
    check = first_selection(key)
    if split == "val":
        grid = [check] + ([[16.0, 2.5, 0.5], [64.0, 1.25, 0.25]] if _smoke() else NEW_GRID)
    else:
        grid = [check, _val_report()["selection"][key]]
    return {"experiment": "E126", "protocol": PROTOCOL, "key": key, "benchmark": frozen["benchmark"],
            "split": split, "start": frozen["start"], "models": {"G": frozen["models"]["G"]},
            "base_config": frozen["base_config"], "frozen_from": str(directory),
            "variants": [{"name": RETIMED, "arm": "gpmm_fusion", "model": "G",
                          "options": {"grid": grid, "iterations": 25, "timing": "registered"}}]}


def cmd_run(split: str) -> None:
    if split not in ("val", "test"):
        raise SystemExit("split must be val or test")
    if split == "test" and _smoke():
        raise SystemExit("the code-path check does not touch test")
    keys = KEYS if split == "val" else changed_keys()
    if not keys:
        print("[test] no selection changed: nothing is run on test", flush=True)
        return
    stage_dir = _out() / split
    stage_dir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        current = spec(key, split)
        spec_path = stage_dir / f"{key}.json"
        spec_path.write_text(json.dumps(current, indent=2) + "\n")
        if not _smoke() and E116._complete(current, stage_dir / E116._digest(current)):
            print(f"[{split}/{key}] complete, not re-run", flush=True)
            continue
        environment = dict(os.environ, R4D_SPEC=str(spec_path), R4D_OUT=str(stage_dir),
                           R4D_SHARD="0/30" if _smoke() else "0/1")
        environment.pop("R4D_ALLOW_TEST", None)
        if split == "test":
            environment["R4D_ALLOW_TEST"] = "1"
        print(f"[{split}/{key}] running {spec_path}", flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / "e59_unknown_alignment.py")], env=environment, check=True)
        if not _smoke() and not E116._complete(current, stage_dir / E116._digest(current)):
            raise RuntimeError(f"{key} finished without every sample")


# ---------------------------------------------------------------- analysis


def _own_rows(split: str, key: str) -> Path:
    stage_dir = _out() / split
    return stage_dir / E116._digest(json.loads((stage_dir / f"{key}.json").read_text()))


def _by_config(row: dict) -> dict:
    return ((row["variants"].get(RETIMED) or {}).get("extras") or {}).get("by_config") or {}


def _finite(scores: dict) -> bool:
    return all(scores.get(k) is not None and np.isfinite(scores[k]) for k in ("heldout_cmr_mm", "heldout_tee_mm"))


def refit_check(own: list, stored: list, setting: str) -> dict:
    """E125's selected setting, fitted again here, against E125's stored rows."""

    reference = {r["sample"]: _by_config(r).get(setting) for r in stored}
    errors, pose, missing = [], [], 0
    for row in own:
        ours, theirs = _by_config(row).get(setting), reference.get(row["sample"])
        if not (ours and theirs and _finite(ours) and _finite(theirs)):
            missing += 1
            continue
        errors += [abs(ours[k] - theirs[k]) for k in ("heldout_cmr_mm", "heldout_tee_mm")]
        pose += [abs(ours[k] - theirs[k]) for k in POSE_KEYS]
    worst = float(max(errors)) if errors else float("nan")
    worst_pose = float(max(pose)) if pose else float("nan")
    return {"setting": setting, "samples_compared": len(errors) // 2, "not_comparable": missing,
            "max_abs_difference_mm": worst, "max_pose_timing_difference": worst_pose,
            "passed": bool(errors and missing == 0 and worst <= E125.TOLERANCE_MM
                           and worst_pose <= E125.POSE_TOLERANCE)}


def merged_rows(first: list, new: list) -> list:
    """One pseudo-variant per setting (``retimed/<setting>``): E125's rows for the
    settings it scored, this run's rows for the others."""

    extension = {r["sample"]: _by_config(r) for r in new}
    out = []
    for row in first:
        if row["sample"] not in extension:
            raise RuntimeError(f"sample {row['sample']} is missing from the extension")
        outcome = row["variants"].get(RETIMED) or {}
        settings = dict(extension[row["sample"]])
        settings.update(_by_config(row))          # a setting E125 scored keeps E125's row
        variants = dict(row["variants"])
        for config, scores in settings.items():
            variants[f"retimed/{config}"] = dict(outcome, **scores, succeeded=_finite(scores))
        out.append(dict(row, variants=variants))
    if len(out) != len(new):
        raise RuntimeError("E125 and the extension do not cover the same samples")
    return out


def edges(config: list) -> dict:
    """Whether a setting sits at an edge of the extended grid."""

    scale, width, noise = config
    return {"scale": bool(scale == SCALES[-1]), "width": bool(scale > 0 and width in (WIDTHS[0], WIDTHS[-1])),
            "noise": bool(noise in (NOISES[0], NOISES[-1]))}


def select(scores: dict, failures: dict) -> list:
    """E115's rule over the settings without a failed fit."""

    eligible = {n: v for n, v in scores.items() if np.isfinite(v) and failures[n] == 0}
    return [float(v) for v in min(eligible, key=eligible.get).split(",")]


def _best_by(scores: dict, failures: dict, axis: int) -> dict:
    best = {}
    for name, value in scores.items():
        config = [float(v) for v in name.split(",")]
        if config[0] == 0 or failures[name] or not np.isfinite(value):
            continue
        best[config[axis]] = min(best.get(config[axis], np.inf), value)
    return {f"{k:g}": float(v) for k, v in sorted(best.items())}


def analyze_val() -> dict:
    stage = _load("e62_stage_b")
    first_report = json.loads((E125.REPORTS / "E125_val.json").read_text())
    report = {"experiment": "E126", "protocol": PROTOCOL, "split": "val", "post_hoc": True,
              "rule": "E115's: sum of the median held-out CMR and TEE errors, per primary, over settings "
                      "without a failed fit",
              "scales_mm": list(SCALES), "widths_mm": list(WIDTHS), "noises_mm": list(NOISES),
              "settings": {"first_grid": len(FIRST_GRID), "new": len(NEW_GRID), "all": len(FULL_GRID)},
              "selection": {}, "first_selection": {}, "changed": {}, "at_grid_edge": {}, "scores": {},
              "failed_fits": {}, "best_by_scale": {}, "best_by_width": {}, "validation_gain_mm": {},
              "validation_medians": {}, "check": {"arms": {}}}
    passed = True
    for key in KEYS:
        first = E116._rows(E125._own_rows("val", key))
        own = E116._rows(_own_rows("val", key))
        rows = merged_rows(first, own)
        names = [_name(c) for c in FULL_GRID]
        scores = {n: stage.score(rows, f"retimed/{n}", "sum") for n in names}
        failures = {n: sum(1 for r in rows if not (r["variants"].get(f"retimed/{n}") or {}).get("succeeded"))
                    for n in names}
        chosen, before = select(scores, failures), first_selection(key)
        report["scores"][key] = scores
        report["failed_fits"][key] = {n: c for n, c in failures.items() if c}
        report["selection"][key], report["first_selection"][key] = chosen, before
        report["changed"][key] = bool(chosen != before)
        report["at_grid_edge"][key] = edges(chosen)
        report["best_by_scale"][key] = _best_by(scores, failures, 0)
        report["best_by_width"][key] = _best_by(scores, failures, 1)
        report["validation_gain_mm"][key] = float(scores[_name(chosen)] - scores[_name(before)])
        report["validation_medians"][key] = {
            "extended grid, selected": E116._medians(rows, f"retimed/{_name(chosen)}"),
            "first grid, selected (E125)": E116._medians(rows, f"retimed/{_name(before)}")}
        stored = first_report["scores"][key]
        drift = max(abs(scores[n] - stored[n]) for n in stored)
        check = refit_check(own, first, _name(before))
        gaps = [r["variants"][f"retimed/{_name(chosen)}"]["attachment_residual_mm"] for r in rows]
        check.update({"first_grid_scores_compared": len(stored), "max_first_grid_score_difference_mm": float(drift),
                      "max_gap_selected_mm": float(max(gaps)),
                      "failed_fits_first_grid": int(sum(failures[_name(c)] for c in FIRST_GRID)),
                      "failed_fits_new_settings": int(sum(failures[_name(c)] for c in NEW_GRID)),
                      "new_settings_with_a_failed_fit": int(sum(1 for c in NEW_GRID if failures[_name(c)]))})
        check["passed"] = bool(check["passed"] and len(stored) == len(FIRST_GRID) and drift <= 1e-9
                               and max(gaps) <= E125.GAP_LIMIT_MM)
        report["check"]["arms"][key] = check
        passed &= check["passed"]
        print("[val/%s] selected %s sum %.4f (E125's %s %.4f) | changed %s | edge %s | by scale %s | check %s"
              % (key, chosen, scores[_name(chosen)], before, scores[_name(before)], report["changed"][key],
                 report["at_grid_edge"][key], report["best_by_scale"][key], check), flush=True)
    report["check"]["passed"] = bool(passed)
    report["any_change"] = bool(any(report["changed"].values()))
    return report


COMPARISONS = ((WIDE, RETIMED), (WIDE, STORED), (ROOTED, WIDE), (FIELD, WIDE), (WIDE, LATE))


def analyze_test() -> dict:
    stage = _load("e62_stage_b")
    validation = _val_report()
    selection = validation["selection"]
    field_selection = json.loads((E116.REPORTS / "E116_val.json").read_text())["selection"]
    report = {"experiment": "E126", "protocol": PROTOCOL, "split": "test", "post_hoc": True,
              "selection": selection, "first_selection": validation["first_selection"],
              "changed": validation["changed"], "at_grid_edge": validation["at_grid_edge"],
              "statistic": "E62, %d identity resamples, seed %d" % (stage.RESAMPLES, stage.SEED),
              "benchmarks": {}, "check": {"arms": {}}}
    passed = True
    e116 = E125._results() / "e116" / "test"
    for key in KEYS:
        if not validation["changed"][key]:
            report["benchmarks"][key] = {"note": "selection unchanged: E125's test row is the control's"}
            continue
        first_dir, own_dir = E125._own_rows("test", key), _own_rows("test", key)
        own = E116._rows(own_dir)
        check = refit_check(own, E116._rows(first_dir), _name(validation["first_selection"][key]))
        wide = {r["sample"]: _by_config(r)[_name(selection[key])] for r in own}
        _, rooted_dir = E116._frozen(key)
        field_dir = e116 / json.loads((e116 / "index.json").read_text())[f"{key}/full"]
        rows = E116._expanded(_load_with_samples([first_dir, rooted_dir, E125._stored_e115("test", key), field_dir]),
                              field_selection[key])
        if {r["sample"] for r in rows} != set(wide):
            raise RuntimeError(f"{key}: the extension and the stored rows do not cover the same test samples")
        for row in rows:
            scores = wide[row["sample"]]
            row["variants"][WIDE] = dict(row["variants"][RETIMED], **scores, succeeded=_finite(scores))
        arms = (LATE, STORED, RETIMED, WIDE, ROOTED, FIELD)
        medians = {arm: E116._medians(rows, arm) for arm in arms}
        gap = medians[WIDE]["attachment_residual_mm"]
        check["wide_median_gap_mm"] = gap
        check["wide_failed_fits"] = medians[WIDE]["failures"]
        check["passed"] = bool(check["passed"] and gap <= E125.GAP_LIMIT_MM)
        report["check"]["arms"][key] = check
        passed &= check["passed"]
        differences = {}
        for first, second in COMPARISONS:
            comparison = stage.paired(rows, first, second)
            for endpoint in POSE_KEYS:
                comparison[endpoint] = E115.paired_endpoint(rows, first, second, endpoint, stage)
            differences[f"{first} minus {second}"] = comparison
        report["benchmarks"][key] = {"medians": medians, "differences": differences}
        print(f"[test/{key}] " + " | ".join(
            "%s cmr %.3f tee %.3f gap %.2g phase %.4f rot %.2f trans %.2f fail %d" % (
                arm, medians[arm]["heldout_cmr_mm"], medians[arm]["heldout_tee_mm"],
                medians[arm]["attachment_residual_mm"], medians[arm]["phase_map_cycles"],
                medians[arm]["rotation_deg"], medians[arm]["translation_mm"], medians[arm]["failures"])
            for arm in arms) + f" | check {check['passed']}", flush=True)
        for label, comparison in differences.items():
            print(f"[test/{key}] {label}: " + "; ".join("%s %+.4f [%+.4f, %+.4f]" % (
                k, comparison[k]["observed"], comparison[k]["lower"], comparison[k]["upper"])
                for k in ("sum", "cmr", "tee", "phase_map_cycles", "rotation_deg")), flush=True)
    report["check"]["passed"] = bool(passed)

    def below(key, first, second, endpoint):
        if not validation["changed"][key]:
            return None                           # E125's row stands; see E125_test.json
        entry = report["benchmarks"][key]["differences"][f"{first} minus {second}"][endpoint]
        return bool(np.isfinite(entry["upper"]) and entry["upper"] < 0)

    report["predictions"] = {
        "X1_selection_moves_to_a_larger_scale": {
            k: bool(selection[k][0] > validation["first_selection"][k][0]) for k in KEYS},
        "X2_validation_gain_below_0.05_mm": {
            k: bool(abs(validation["validation_gain_mm"][k]) < 0.05) for k in KEYS},
        "X3_shared_field_sum_lower_than_control": {k: below(k, FIELD, WIDE, "sum") for k in KEYS},
        "X4_rooted4d_rotation_lower_than_control_realistic": {"v4n96o": below("v4n96o", ROOTED, WIDE, "rotation_deg")},
    }
    return report


def _load_with_samples(directories) -> list:
    """``e62_stage_b.load_rows`` with each row's sample name kept."""

    rows = {}
    for directory in directories:
        for row in E116._rows(directory):
            merged = rows.setdefault(row["sample"], {"sample": row["sample"], "identity": row["identity"],
                                                     "variants": {}})
            merged["variants"].update(row["variants"])
    return list(rows.values())


def cmd_analyze(split: str) -> None:
    report = analyze_val() if split == "val" else analyze_test()
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"E126_{split}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    if split == "test":
        print(json.dumps(report["predictions"], indent=1))
    else:
        print("selection", json.dumps(report["selection"]), "| changed", json.dumps(report["changed"]))
    print("wrote", out, "| checks passed:", report["check"]["passed"])


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    {"run": cmd_run, "analyze": cmd_analyze}[command](*arguments)
