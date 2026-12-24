"""E125: GPMM fusion with its timing re-estimated.

Protocol: ``Docs/E125_GPMM_TIMING_PROTOCOL_2026-12-23.md`` (post hoc, after a
review; written before any E125 fit). E115's GPMM fusion keeps the shared
start's phase offset. Here the offset, the monotone warp and the pose are first
registered against the CMR-only posterior on the vertices both modalities
observe (``recent_fusion.register_gpmm_timing``), with late fusion's
registration routine, and GPMM fusion then runs with that timing. Its grid is
E115's, selected again on validation; test is scored once. E115's own row is
re-run at its selected setting as the code check.

    R4D_RESULTS=<results root> R4D_E125_OUT=<dir> python e125_gpmm_timing.py run val
    python e125_gpmm_timing.py analyze val    -> results/benchmark/E125/E125_val.json
    ... run test ; analyze test               -> results/benchmark/E125/E125_test.json

``R4D_E125_SMOKE=1`` runs two validation samples with two settings into a
separate directory, as a code-path check.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = "Docs/E125_GPMM_TIMING_PROTOCOL_2026-12-23.md"
REPORTS = Path(os.environ.get("R4D_E125_REPORTS", "results/benchmark/E125"))
KEYS = ("v4n96o", "v3n96o")
RETIMED, RERUN, STORED = "GPMM-G/retimed", "GPMM-G/rerun", "GPMM-G"
POSE_KEYS = ("rotation_deg", "translation_mm", "phase_map_cycles")
TOLERANCE_MM = 5e-3
POSE_TOLERANCE = 1e-3
GAP_LIMIT_MM = 1e-9


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E115 = _load("e115_recent_fusion")
E116 = _load("e116_residual_field")
ROOTED, LATE = E116.ROOTED, E116.LATE
FIELD = E116.OURS["shared"]
GRID = E115.GPMM_GRID


def _smoke() -> bool:
    return os.environ.get("R4D_E125_SMOKE") == "1"


def _out() -> Path:
    return Path(os.environ["R4D_E125_OUT"]) / ("smoke" if _smoke() else "")


def _results() -> Path:
    return Path(os.environ["R4D_RESULTS"])


def _name(config) -> str:
    return ",".join(f"{float(v):g}" for v in config)


def frozen_setting(key: str) -> list:
    """The (scale, width, noise) E115 selected for GPMM fusion on this primary."""

    return json.loads((E115.REPORTS / "E115_val.json").read_text())["selection"][key][STORED]


def _selection() -> dict:
    report = json.loads((REPORTS / "E125_val.json").read_text())
    if not report["check"]["passed"]:
        raise SystemExit("the validation checks did not pass")
    return report["selection"]


def spec(key: str, split: str) -> dict:
    frozen, directory = E116._frozen(key)
    if split == "val":
        grid = [[8.0, 10.0, 0.5], [0.0, 0.0, 1.0]] if _smoke() else GRID
    else:
        grid = [_selection()[key]]
    return {"experiment": "E125", "protocol": PROTOCOL, "key": key, "benchmark": frozen["benchmark"],
            "split": split, "start": frozen["start"], "models": {"G": frozen["models"]["G"]},
            "base_config": frozen["base_config"], "frozen_from": str(directory),
            "variants": [
                {"name": RETIMED, "arm": "gpmm_fusion", "model": "G",
                 "options": {"grid": grid, "iterations": 25, "timing": "registered"}},
                {"name": RERUN, "arm": "gpmm_fusion", "model": "G",
                 "options": {"grid": [frozen_setting(key)], "iterations": 25}}]}


def cmd_run(split: str) -> None:
    if split not in ("val", "test"):
        raise SystemExit("split must be val or test")
    if split == "test" and _smoke():
        raise SystemExit("the code-path check does not touch test")
    stage_dir = _out() / split
    stage_dir.mkdir(parents=True, exist_ok=True)
    for key in KEYS:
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


def _stored_e115(split: str, key: str) -> Path:
    directory = _results() / "e115" / split
    return directory / json.loads((directory / "index.json").read_text())[f"{key}/full"]


def _rerun_check(own: list, stored: list, key: str) -> dict:
    """E115's GPMM fusion, re-run here at its selected setting, against its stored rows."""

    setting = _name(frozen_setting(key))
    reference = {r["sample"]: (((r["variants"].get(STORED) or {}).get("extras") or {}).get("by_config") or {})
                 for r in stored}
    errors, pose, missing = [], [], 0
    for row in own:
        ours = (((row["variants"].get(RERUN) or {}).get("extras") or {}).get("by_config") or {}).get(setting)
        theirs = (reference.get(row["sample"]) or {}).get(setting)
        if not (ours and theirs):
            missing += 1
            continue
        errors += [abs(ours[k] - theirs[k]) for k in ("heldout_cmr_mm", "heldout_tee_mm")]
        pose += [abs(ours[k] - theirs[k]) for k in POSE_KEYS]
    worst = float(max(errors)) if errors else float("nan")
    worst_pose = float(max(pose)) if pose else float("nan")
    return {"setting": setting, "samples_compared": len(errors) // 2, "not_comparable": missing,
            "max_abs_difference_mm": worst, "max_pose_timing_difference": worst_pose,
            "passed": bool(errors and missing == 0 and worst <= TOLERANCE_MM and worst_pose <= POSE_TOLERANCE)}


def _by_setting(rows: list) -> list:
    """One outcome per scored setting of the re-timed arm (``retimed/<setting>``)."""

    out = []
    for row in rows:
        variants = dict(row["variants"])
        outcome = variants.get(RETIMED) or {}
        for config, scores in ((outcome.get("extras") or {}).get("by_config") or {}).items():
            merged = dict(outcome, **scores)
            merged["succeeded"] = all(merged.get(k) is not None and np.isfinite(merged[k])
                                      for k in ("heldout_cmr_mm", "heldout_tee_mm"))
            variants[f"retimed/{config}"] = merged
        out.append(dict(row, variants=variants))
    return out


def analyze_val() -> dict:
    stage = _load("e62_stage_b")
    report = {"experiment": "E125", "protocol": PROTOCOL, "split": "val", "post_hoc": True,
              "rule": "E115's: sum of the median held-out CMR and TEE errors, per primary",
              "selection": {}, "frozen_timing_setting": {}, "scores": {}, "at_grid_edge": {},
              "validation_medians": {}, "check": {"arms": {}}}
    passed = True
    for key in KEYS:
        own = E116._rows(_own_rows("val", key))
        rows = _by_setting(own)
        scores = {_name(c): stage.score(rows, f"retimed/{_name(c)}", "sum") for c in GRID}
        finite = {n: v for n, v in scores.items() if np.isfinite(v)}
        chosen = [float(v) for v in min(finite, key=finite.get).split(",")]
        report["scores"][key] = scores
        report["selection"][key] = chosen
        report["frozen_timing_setting"][key] = frozen_setting(key)
        report["at_grid_edge"][key] = {
            "scale": bool(chosen[0] in (E115.SCALES[0], E115.SCALES[-1])),
            "width": bool(chosen[0] > 0 and chosen[1] in (E115.WIDTHS[0], E115.WIDTHS[-1])),
            "noise": bool(chosen[2] in (E115.NOISES[0], E115.NOISES[-1]))}
        selected, rerun = f"retimed/{_name(chosen)}", RERUN
        report["validation_medians"][key] = {"re-timed, selected": E116._medians(rows, selected),
                                             "start timing (E115's setting)": E116._medians(rows, rerun)}
        gaps = [r["variants"][selected]["attachment_residual_mm"] for r in rows if r["variants"][selected]["succeeded"]]
        check = _rerun_check(own, E116._rows(_stored_e115("val", key)), key)
        check["max_gap_selected_mm"] = float(max(gaps)) if gaps else float("nan")
        check["failed_fits_selected"] = int(len(rows) - len(gaps))
        check["passed"] = bool(check["passed"] and gaps and max(gaps) <= GAP_LIMIT_MM)
        report["check"]["arms"][key] = check
        passed &= check["passed"]
        ours, start = (report["validation_medians"][key][name] for name in (
            "re-timed, selected", "start timing (E115's setting)"))
        print("[val/%s] selected %s sum %.4f | phase map re-timed %.4f vs start %.4f | rotation %.2f vs %.2f | check %s"
              % (key, chosen, scores[_name(chosen)], ours["phase_map_cycles"], start["phase_map_cycles"],
                 ours["rotation_deg"], start["rotation_deg"], check), flush=True)
    report["check"]["passed"] = bool(passed)
    return report


COMPARISONS = ((RETIMED, STORED), (ROOTED, RETIMED), (FIELD, RETIMED), (RETIMED, LATE), (ROOTED, STORED),
               (FIELD, STORED))


def analyze_test() -> dict:
    stage = _load("e62_stage_b")
    selection = _selection()
    field_selection = json.loads((E116.REPORTS / "E116_val.json").read_text())["selection"]
    report = {"experiment": "E125", "protocol": PROTOCOL, "split": "test", "post_hoc": True,
              "selection": selection, "statistic": "E62, %d identity resamples, seed %d" % (stage.RESAMPLES, stage.SEED),
              "benchmarks": {}, "check": {"arms": {}}}
    passed = True
    e116 = _results() / "e116" / "test"
    for key in KEYS:
        own_dir = _own_rows("test", key)
        own = E116._rows(own_dir)
        check = _rerun_check(own, E116._rows(_stored_e115("test", key)), key)
        _, rooted_dir = E116._frozen(key)
        field_dir = e116 / json.loads((e116 / "index.json").read_text())[f"{key}/full"]
        rows = E116._expanded(stage.load_rows([own_dir, rooted_dir, _stored_e115("test", key), field_dir]),
                              field_selection[key])
        arms = (LATE, STORED, RETIMED, ROOTED, FIELD)
        medians = {arm: E116._medians(rows, arm) for arm in arms}
        gap = medians[RETIMED]["attachment_residual_mm"]
        check["retimed_median_gap_mm"] = gap
        check["passed"] = bool(check["passed"] and gap <= GAP_LIMIT_MM)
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
        entry = report["benchmarks"][key]["differences"][f"{first} minus {second}"][endpoint]
        return bool(np.isfinite(entry["upper"]) and entry["upper"] < 0)

    report["predictions"] = {
        "G1_retiming_lowers_gpmm_phase_map": {k: below(k, RETIMED, STORED, "phase_map_cycles") for k in KEYS},
        "G2_rooted4d_phase_map_lower_than_retimed": {k: below(k, ROOTED, RETIMED, "phase_map_cycles") for k in KEYS},
        "G3_rooted4d_rotation_lower_than_retimed_realistic": {"v4n96o": below("v4n96o", ROOTED, RETIMED, "rotation_deg")},
        "G4_shared_field_sum_lower_than_retimed": {k: below(k, FIELD, RETIMED, "sum") for k in KEYS},
    }
    return report


def cmd_analyze(split: str) -> None:
    report = analyze_val() if split == "val" else analyze_test()
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"E125_{split}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    if split == "test":
        print(json.dumps(report["predictions"], indent=1))
    print("wrote", out, "| checks passed:", report["check"]["passed"])


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    {"run": cmd_run, "analyze": cmd_analyze}[command](*arguments)
