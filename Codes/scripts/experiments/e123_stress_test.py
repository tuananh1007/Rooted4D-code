"""E123: the frozen methods under non-Fourier motion and spatially correlated noise.

Protocol: ``Docs/E123_STRESS_TEST_PROTOCOL_2026-12-23.md`` (post hoc, after a
review; written before any E123 fit). The 60 test samples of the primary
benchmark are rebuilt in a 2 x 2 design (``rooted4d/synthetic/stress.py``):
stored Fourier motion or periodic B-spline motion, stored independent noise or
spatially correlated noise. Each cell exists twice, with noisy and with
noise-free held-out observations; the fits are the same in both. Rooted4D and
late fusion run at their frozen configurations, each followed by its selected
residual fields. Nothing is selected in E123.

    python e123_stress_test.py build      -> data/derived/e123-v4n96o-<cell>[-truth], E123_build.json
    R4D_RESULTS=<results root> R4D_E119_OUT=<e119 rows> R4D_E123_OUT=<dir> python e123_stress_test.py run
    python e123_stress_test.py analyze    -> results/benchmark/E123/E123_test.json
    python e123_stress_test.py table

``R4D_E123_SMOKE=1`` runs the stored-sample cell only, on two samples, into a
separate directory: a code-path check on fits that already exist.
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
PROTOCOL = "Docs/E123_STRESS_TEST_PROTOCOL_2026-12-23.md"
KEY = "v4n96o"
REPORTS = Path(os.environ.get("R4D_E123_REPORTS", "results/benchmark/E123"))
BASELINE = "fourier-independent"
CELLS = {BASELINE: ("fourier", "independent"), "spline-independent": ("spline", "independent"),
         "fourier-correlated": ("fourier", "correlated"), "spline-correlated": ("spline", "correlated")}
SCORINGS = ("noisy", "truth")
N_CONTROL = 12
CORRELATION_MM = 12.0
#: The run stops if the spline motion's median energy share outside the fitted order is below this.
MINIMUM_OUTSIDE_SHARE = 0.05
R4D_ARM, LF_ARM = "R4D+GP", "LF+field"
#: Names used in the report.
ROOTED, ROOTED_SHARED, ROOTED_SESSION = "Rooted4D", "Rooted4D + shared field", "Rooted4D + per-modality field"
LATE, LATE_SESSION, LATE_SHARED = "Late fusion", "Late fusion + per-modality field", "Late fusion + shared field"
METHODS = (LATE, LATE_SESSION, LATE_SHARED, ROOTED, ROOTED_SESSION, ROOTED_SHARED)
COMPARISONS = ((ROOTED, LATE), (ROOTED_SHARED, ROOTED), (LATE_SESSION, LATE), (ROOTED_SHARED, LATE_SESSION),
               (ROOTED_SESSION, LATE_SESSION), (ROOTED_SHARED, ROOTED_SESSION))
POSE_KEYS = ("rotation_deg", "translation_mm", "phase_map_cycles")
TOLERANCE_MM = 5e-3
POSE_TOLERANCE = 1e-3
GAP_LIMIT_MM = 1e-9


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E116 = _load("e116_residual_field")
E119 = _load("e119_late_fusion_field")


def _smoke() -> bool:
    return os.environ.get("R4D_E123_SMOKE") == "1"


def _out() -> Path:
    return Path(os.environ["R4D_E123_OUT"])


def root(cell: str, scoring: str) -> Path:
    return Path(f"data/derived/e123-{KEY}-{cell}" + ("" if scoring == "noisy" else "-truth"))


def _base_root() -> Path:
    return Path(E116._frozen(KEY)[0]["benchmark"])


# ------------------------------------------------------------------- build


def cmd_build() -> None:
    """Write the eight variant roots (test samples only) and the generator's own checks."""

    from rooted4d.experiments.benchmark_eval import sample_paths
    from rooted4d.synthetic.stress import stress_variant

    base = _base_root()
    observation = json.loads((base / "config.resolved.json").read_text())["observation"]
    noise = {"cmr_noise_mm": float(observation["cmr_noise_mm"]), "tee_noise_mm": float(observation["tee_noise_mm"])}
    order = int(observation["fourier_order"])
    paths = sample_paths(base, "test")
    report = {"experiment": "E123", "protocol": PROTOCOL, "base": str(base), "samples": len(paths),
              "n_control": N_CONTROL, "correlation_mm": CORRELATION_MM, "fitted_order": order, **noise,
              "cells": {}, "check": {}}
    ratios = []
    for cell, (motion, noise_kind) in CELLS.items():
        records = {}
        for scoring in SCORINGS:
            target = root(cell, scoring)
            done = target / "stress.json"
            if done.exists():
                records = json.loads(done.read_text())["records"]
                print(f"[build] {target} exists, kept", flush=True)
                continue
            (target / "samples" / "test").mkdir(parents=True, exist_ok=True)
            records = {}
            for path in paths:
                with np.load(path, allow_pickle=True) as blob:
                    data = {name: blob[name] for name in blob.files}
                variant, record = stress_variant(
                    data, motion=motion, noise=noise_kind, heldout=scoring, n_control=N_CONTROL,
                    correlation_mm=CORRELATION_MM, fitted_order=order, **noise)
                np.savez_compressed(target / "samples" / "test" / path.name, **variant)
                records[path.name] = record
            done.write_text(json.dumps({"base": str(base), "cell": cell, "motion": motion, "noise": noise_kind,
                                        "heldout": scoring, "n_control": N_CONTROL,
                                        "correlation_mm": CORRELATION_MM, "records": records}, indent=1) + "\n")
            print(f"[build] wrote {target} ({len(paths)} samples)", flush=True)
        values = list(records.values())
        ratios += [r[k] for r in values for k in ("stored_cmr_noise_ratio", "stored_tee_noise_ratio")]
        report["cells"][cell] = {k: {"median": float(np.median([r[k] for r in values])),
                                     "min": float(np.min([r[k] for r in values])),
                                     "max": float(np.max([r[k] for r in values]))}
                                 for k in ("rms_mm", "outside_rms_mm", "outside_energy_share",
                                           "cmr_noise_std_mm", "tee_noise_std_mm")}
    # The stored-sample cell, read back from disk, is the stored benchmark.
    identical = True
    for path in paths:
        with np.load(path, allow_pickle=True) as stored, \
                np.load(root(BASELINE, "noisy") / "samples" / "test" / path.name, allow_pickle=True) as written:
            identical &= all(bool(np.array_equal(stored[name], written[name])) for name in stored.files
                             if not name.endswith("_surface_likelihood"))
    share = min(report["cells"][c]["outside_energy_share"]["median"] for c, (m, _) in CELLS.items() if m == "spline")
    report["check"] = {
        "stored_noise_ratio_range": [float(min(ratios)), float(max(ratios))],
        "generator_formula_reproduced": bool(0.95 <= min(ratios) and max(ratios) <= 1.05),
        "baseline_cell_is_the_stored_sample": bool(identical),
        "spline_median_outside_energy_share": float(share),
        "misspecification_is_material": bool(share >= MINIMUM_OUTSIDE_SHARE),
    }
    report["check"]["passed"] = bool(report["check"]["generator_formula_reproduced"] and identical
                                     and report["check"]["misspecification_is_material"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "E123_build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"cells": report["cells"], "check": report["check"]}, indent=1))
    if not report["check"]["passed"]:
        raise SystemExit("the build checks did not pass; nothing is fitted")


# --------------------------------------------------------------------- run


def spec(cell: str, scoring: str) -> dict:
    frozen, directory = E116._frozen(KEY)
    rooted = next(v for v in frozen["variants"] if v["name"] == E116.ROOTED)
    late = E119._late(frozen)
    chosen = E116._selection()[KEY]
    return {"experiment": "E123", "protocol": PROTOCOL, "key": KEY, "cell": cell, "scoring": scoring,
            "benchmark": str(root(cell, scoring)), "model_benchmark": frozen["benchmark"], "split": "test",
            "start": frozen["start"], "models": {"S": frozen["models"]["S"]}, "base_config": frozen["base_config"],
            "frozen_from": str(directory),
            "variants": [
                {"name": R4D_ARM, "arm": "rooted4d_residual_field", "model": rooted["model"],
                 "overrides": rooted["overrides"],
                 "options": {"configs": [chosen[E116.OURS["shared"]], chosen[E116.OURS["session"]]]}},
                {"name": LF_ARM, "arm": "late_fusion_residual_field", "model": late["model"],
                 "options": {"modality_overrides": late["options"]["modality_overrides"],
                             "configs": E119.configs(KEY, "test")}}]}


def _stage_dir() -> Path:
    return _out() / ("smoke" if _smoke() else "test")


def cmd_run() -> None:
    build = json.loads((REPORTS / "E123_build.json").read_text())
    if not build["check"]["passed"]:
        raise SystemExit("the build checks did not pass")
    stage_dir = _stage_dir()
    stage_dir.mkdir(parents=True, exist_ok=True)
    cells = [(BASELINE, "noisy")] if _smoke() else [(c, s) for c in CELLS for s in SCORINGS]
    for cell, scoring in cells:
        name = f"{cell}_{scoring}"
        current = spec(cell, scoring)
        spec_path = stage_dir / f"{name}.json"
        spec_path.write_text(json.dumps(current, indent=2) + "\n")
        if not _smoke() and E116._complete(current, stage_dir / E116._digest(current)):
            print(f"[{name}] complete, not re-run", flush=True)
            continue
        environment = dict(os.environ, R4D_SPEC=str(spec_path), R4D_OUT=str(stage_dir),
                           R4D_SHARD="0/30" if _smoke() else "0/1", R4D_ALLOW_TEST="1")
        print(f"[{name}] running {spec_path}", flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / "e59_unknown_alignment.py")], env=environment, check=True)
        if not _smoke() and not E116._complete(current, stage_dir / E116._digest(current)):
            raise RuntimeError(f"{name} finished without every sample")


# ---------------------------------------------------------------- analysis


def _rows_of(cell: str, scoring: str) -> list:
    stage_dir = _stage_dir()
    current = json.loads((stage_dir / f"{cell}_{scoring}.json").read_text())
    return E116._rows(stage_dir / E116._digest(current))


def _finite(outcome: dict) -> bool:
    return all(outcome.get(k) is not None and np.isfinite(outcome[k]) for k in ("heldout_cmr_mm", "heldout_tee_mm"))


def expand(rows: list) -> list:
    """One named outcome per method from the two arms' rows."""

    chosen = E116._selection()[KEY]
    late_chosen = E119._selection()[KEY]
    out = []
    for row in rows:
        variants = {}
        ours = row["variants"].get(R4D_ARM) or {}
        extras = ours.get("extras") or {}
        if extras:
            pose = {k: ours.get(k) for k in POSE_KEYS}
            variants[ROOTED] = dict(pose, **extras["rooted4d"])
            for name, variant in ((ROOTED_SHARED, E116.OURS["shared"]), (ROOTED_SESSION, E116.OURS["session"])):
                variants[name] = dict(pose, **extras["by_config"][E116._name(chosen[variant])])
        theirs = row["variants"].get(LF_ARM) or {}
        extras = theirs.get("extras") or {}
        if extras:
            pose = {k: extras["late_fusion"].get(k) for k in POSE_KEYS}
            variants[LATE] = dict(extras["late_fusion"])
            for name, variant in ((LATE_SESSION, E119.OURS["session"]), (LATE_SHARED, E119.OURS["shared"])):
                variants[name] = dict(pose, **extras["by_config"][E116._name(late_chosen[variant])])
        for outcome in variants.values():
            outcome["succeeded"] = _finite(outcome)
        for name in METHODS:
            variants.setdefault(name, {"succeeded": False})
        out.append({"sample": row["sample"], "identity": row["identity"], "variants": variants,
                    "arms": {R4D_ARM: ours, LF_ARM: theirs}})
    return out


def _reproduction(rows: list) -> dict:
    """The stored-sample cell against E116's and E119's stored test rows."""

    e116 = _results() / "e116" / "test"
    stored_rooted = {r["sample"]: r["variants"].get(R4D_ARM) or {} for r in E116._rows(
        e116 / json.loads((e116 / "index.json").read_text())[f"{KEY}/full"])}
    stored_late = {r["sample"]: r["variants"].get(LF_ARM) or {} for r in E116._rows(
        E119._out() / "test" / E119._index("test")[KEY])}
    errors, pose, missing = [], [], 0
    for row in rows:
        for arm, stored, base_key in ((R4D_ARM, stored_rooted, "rooted4d"), (LF_ARM, stored_late, "late_fusion")):
            ours, theirs = row["arms"][arm], stored.get(row["sample"]) or {}
            if not (ours.get("extras") and theirs.get("extras")):
                missing += 1
                continue
            a, b = ours["extras"], theirs["extras"]
            errors += [abs(a[base_key][k] - b[base_key][k]) for k in ("heldout_cmr_mm", "heldout_tee_mm")]
            for name in set(a["by_config"]) & set(b["by_config"]):
                errors += [abs(a["by_config"][name][k] - b["by_config"][name][k])
                           for k in ("heldout_cmr_mm", "heldout_tee_mm", "attachment_residual_mm")]
            source = (ours, theirs) if arm == R4D_ARM else (a[base_key], b[base_key])
            pose += [abs(source[0][k] - source[1][k]) for k in POSE_KEYS]
    worst = float(max(errors)) if errors else float("nan")
    worst_pose = float(max(pose)) if pose else float("nan")
    return {"compared_with": "E116 and E119 stored test rows", "not_comparable": missing,
            "max_abs_difference_mm": worst, "max_pose_timing_difference": worst_pose,
            "passed": bool(errors and missing == 0 and worst <= TOLERANCE_MM and worst_pose <= POSE_TOLERANCE)}


def _results() -> Path:
    return Path(os.environ["R4D_RESULTS"])


def _same_fits(noisy: list, truth: list) -> float:
    """Largest pose or timing difference between a cell's two scorings (the fits are the same)."""

    other = {r["sample"]: r for r in truth}
    worst = 0.0
    for row in noisy:
        for name in (ROOTED, LATE):
            a, b = row["variants"][name], other[row["sample"]]["variants"][name]
            if a.get("succeeded") and b.get("succeeded"):
                worst = max(worst, max(abs(a[k] - b[k]) for k in POSE_KEYS))
    return float(worst)


def _excludes_below(entry: dict) -> bool:
    return bool(np.isfinite(entry["upper"]) and entry["upper"] < 0)


def _excludes_above(entry: dict) -> bool:
    return bool(np.isfinite(entry["lower"]) and entry["lower"] > 0)


def analyze() -> dict:
    stage = _load("e62_stage_b")
    paired_endpoint = _load("e115_recent_fusion").paired_endpoint
    build = json.loads((REPORTS / "E123_build.json").read_text())
    report = {"experiment": "E123", "protocol": PROTOCOL, "key": KEY, "post_hoc": True,
              "statistic": "E62, %d identity resamples, seed %d" % (stage.RESAMPLES, stage.SEED),
              "build": {"cells": build["cells"], "check": build["check"]},
              "cells": {}, "against_stored_cell": {}, "check": {}}
    expanded = {(c, s): expand(_rows_of(c, s)) for c in CELLS for s in SCORINGS}
    worst_gap, worst_twin, failures = 0.0, 0.0, 0
    for cell in CELLS:
        entry = {}
        for scoring in SCORINGS:
            rows = expanded[(cell, scoring)]
            medians = {name: E116._medians(rows, name) for name in METHODS}
            failures += sum(m["failures"] for m in medians.values())
            differences = {}
            for first, second in COMPARISONS:
                comparison = stage.paired(rows, first, second)
                for endpoint in POSE_KEYS:
                    comparison[endpoint] = paired_endpoint(rows, first, second, endpoint, stage)
                differences[f"{first} minus {second}"] = comparison
            entry[scoring] = {"medians": medians, "differences": differences}
            for name in (ROOTED, ROOTED_SHARED, ROOTED_SESSION):
                gaps = [r["variants"][name]["attachment_residual_mm"] for r in rows if r["variants"][name]["succeeded"]]
                worst_gap = max(worst_gap, max(gaps) if gaps else np.inf)
        worst_twin = max(worst_twin, _same_fits(expanded[(cell, "noisy")], expanded[(cell, "truth")]))
        report["cells"][cell] = entry

    # Each method in a stress cell against itself on the stored samples, same identities.
    for cell in CELLS:
        if cell == BASELINE:
            continue
        report["against_stored_cell"][cell] = {}
        for scoring in SCORINGS:
            reference = {r["sample"]: r for r in expanded[(BASELINE, scoring)]}
            merged = [{"identity": r["identity"], "variants": {
                **{f"stress|{n}": r["variants"][n] for n in METHODS},
                **{f"stored|{n}": reference[r["sample"]]["variants"][n] for n in METHODS}}}
                for r in expanded[(cell, scoring)]]
            block = {}
            for name in METHODS:
                comparison = stage.paired(merged, f"stress|{name}", f"stored|{name}")
                for endpoint in POSE_KEYS:
                    comparison[endpoint] = paired_endpoint(merged, f"stress|{name}", f"stored|{name}", endpoint, stage)
                block[name] = comparison
            report["against_stored_cell"][cell][scoring] = block

    reproduction = _reproduction(expanded[(BASELINE, "noisy")])
    report["check"] = {"stored_cell_reproduces": reproduction, "max_rooted4d_gap_mm": float(worst_gap),
                       "max_pose_difference_between_scorings": worst_twin, "failed_fits": int(failures),
                       "build": build["check"]}
    report["check"]["passed"] = bool(reproduction["passed"] and worst_gap <= GAP_LIMIT_MM
                                     and worst_twin <= POSE_TOLERANCE and build["check"]["passed"])

    stress_cells = [c for c in CELLS if c != BASELINE]

    def difference(cell, scoring, first, second):
        return report["cells"][cell][scoring]["differences"][f"{first} minus {second}"]

    report["predictions"] = {
        "S1_rooted4d_gap_is_zero": {c: bool(max(
            report["cells"][c]["noisy"]["medians"][n]["attachment_residual_mm"]
            for n in (ROOTED, ROOTED_SHARED, ROOTED_SESSION)) <= GAP_LIMIT_MM) for c in stress_cells},
        "S2_no_detectable_cost_against_late_fusion": {
            c: {s: not _excludes_above(difference(c, s, ROOTED, LATE)["sum"]) for s in SCORINGS}
            for c in stress_cells},
        "S3_phase_lower_than_late_fusion": {
            c: _excludes_below(difference(c, "noisy", ROOTED, LATE)["phase_map_cycles"]) for c in stress_cells},
        "S4_rotation_lower_than_late_fusion": {
            c: _excludes_below(difference(c, "noisy", ROOTED, LATE)["rotation_deg"]) for c in stress_cells},
        "S5_shared_field_lowers_rooted4d_sum": {
            c: {s: _excludes_below(difference(c, s, ROOTED_SHARED, ROOTED)["sum"]) for s in SCORINGS}
            for c in stress_cells},
    }
    return report


def cmd_analyze() -> None:
    report = analyze()
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "E123_test.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["predictions"], indent=1))
    print(json.dumps(report["check"], indent=1))
    print("wrote", out, "| checks passed:", report["check"]["passed"])
    print(table())


def table() -> str:
    """Medians per cell and scoring, and Rooted4D minus late fusion."""

    report = json.loads((REPORTS / "E123_test.json").read_text())
    lines = []
    for cell, entry in report["cells"].items():
        for scoring in SCORINGS:
            lines.append(f"## {cell}, held-out {scoring}")
            lines.append("method | CMR | TEE | gap | phase | rot | trans | fail")
            for name in METHODS:
                m = entry[scoring]["medians"][name]
                lines.append("%s | %.3f | %.3f | %.2g | %.4f | %.2f | %.2f | %d" % (
                    name, m["heldout_cmr_mm"], m["heldout_tee_mm"], m["attachment_residual_mm"],
                    m["phase_map_cycles"], m["rotation_deg"], m["translation_mm"], m["failures"]))
            for label, comparison in entry[scoring]["differences"].items():
                lines.append("%s: " % label + "; ".join(
                    "%s %+.3f [%+.3f, %+.3f]" % (k, comparison[k]["observed"], comparison[k]["lower"],
                                                comparison[k]["upper"])
                    for k in ("sum", "cmr", "tee", "phase_map_cycles", "rotation_deg")))
    return "\n".join(lines)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "table":
        print(table())
    else:
        {"build": cmd_build, "run": cmd_run, "analyze": cmd_analyze}[command]()
