"""E124: the residual field's width grid extended below 5 mm.

Protocol: ``Docs/E124_FIELD_WIDTH_PROTOCOL_2026-12-23.md`` (post hoc, after a
review; written before any E124 fit). E116 and E119 selected the field's width
from {5, 10, 20, 40, 80} mm and every selection but one was 5 mm, the smallest.
E124 adds 2.5 and 1.25 mm, with E116's scale grid, for Rooted4D's field and for
late fusion's, on the validation samples of both 96-node primaries, and selects
again by E116's rule. Where a selection changes, the new and the frozen
settings are scored once on test. The paper's main configuration stays as
frozen.

    R4D_RESULTS=<results root> R4D_E119_OUT=<e119 rows> R4D_E124_OUT=<dir> python e124_field_width.py run val
    python e124_field_width.py analyze val    -> results/benchmark/E124/E124_val.json
    ... run test ; analyze test               -> results/benchmark/E124/E124_test.json

``R4D_E124_SMOKE=1`` runs two validation samples with four settings into a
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
PROTOCOL = "Docs/E124_FIELD_WIDTH_PROTOCOL_2026-12-23.md"
REPORTS = Path(os.environ.get("R4D_E124_REPORTS", "results/benchmark/E124"))
KEYS = ("v4n96o", "v3n96o")
NEW_WIDTHS = (1.25, 2.5)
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
WIDTHS = NEW_WIDTHS + E116.WIDTHS
SCALES = E116.SCALES
SHARINGS = ("shared", "session")
ZERO = {sharing: [sharing, 0.0, 0.0, E116.NO_FIELD_WIDTH] for sharing in SHARINGS}
GRID = {sharing: [ZERO[sharing]] + [[sharing, s0, sd, w] for w, s0, sd in itertools.product(WIDTHS, SCALES, SCALES)
                                    if s0 > 0 or sd > 0] for sharing in SHARINGS}
#: arm -> (variant name in the spec, arm id, base outcome in ``extras``, the field each pipeline is reported with first)
ARMS = {"rooted4d": ("R4D+GP", "rooted4d_residual_field", "rooted4d", "shared"),
        "late_fusion": ("LF+field", "late_fusion_residual_field", "late_fusion", "session")}
BASE_NAMES = {"rooted4d": "Rooted4D", "late_fusion": "Late fusion"}
POSE_KEYS = ("rotation_deg", "translation_mm", "phase_map_cycles")


def _smoke() -> bool:
    return os.environ.get("R4D_E124_SMOKE") == "1"


def _out() -> Path:
    return Path(os.environ["R4D_E124_OUT"]) / ("smoke" if _smoke() else "")


def frozen_selection(arm: str, key: str) -> dict:
    """sharing -> the setting E116 (Rooted4D) or E119 (late fusion) selected."""

    if arm == "rooted4d":
        chosen = json.loads((E116.REPORTS / "E116_val.json").read_text())["selection"][key]
        return {sharing: chosen[E116.OURS[sharing]] for sharing in SHARINGS}
    chosen = json.loads((E119.REPORTS / "E119_val.json").read_text())["selection"][key]
    return {sharing: chosen[E119.OURS[sharing]] for sharing in SHARINGS}


def stored_scores(arm: str, key: str) -> dict:
    report = E116.REPORTS / "E116_val.json" if arm == "rooted4d" else E119.REPORTS / "E119_val.json"
    return json.loads(report.read_text())["scores"][key]


def spec(arm: str, key: str, split: str, configs: list) -> dict:
    frozen, directory = E116._frozen(key)
    name, arm_id, _, _ = ARMS[arm]
    if arm == "rooted4d":
        rooted = next(v for v in frozen["variants"] if v["name"] == E116.ROOTED)
        variant = {"name": name, "arm": arm_id, "model": rooted["model"], "overrides": rooted["overrides"],
                   "options": {"configs": configs}}
    else:
        late = E119._late(frozen)
        variant = {"name": name, "arm": arm_id, "model": late["model"],
                   "options": {"modality_overrides": late["options"]["modality_overrides"], "configs": configs}}
    return {"experiment": "E124", "protocol": PROTOCOL, "key": key, "pipeline": arm, "benchmark": frozen["benchmark"],
            "split": split, "start": frozen["start"], "models": {"S": frozen["models"]["S"]},
            "base_config": frozen["base_config"], "frozen_from": str(directory), "variants": [variant]}


def _unique(configs: list) -> list:
    out = []
    for config in configs:
        if E116._name(config) not in {E116._name(c) for c in out}:
            out.append(list(config))
    return out


def validation_configs(arm: str) -> list:
    first = ARMS[arm][3]
    other = [s for s in SHARINGS if s != first][0]
    configs = GRID[first] + GRID[other]
    if _smoke():
        configs = [ZERO[first], ZERO[other], [first, 4.0, 0.5, 2.5], [other, 4.0, 0.5, 2.5]]
    return configs


def test_plan() -> dict:
    """key -> arm -> the settings scored on test; empty when no selection changed."""

    report = json.loads((REPORTS / "E124_val.json").read_text())
    if not report["check"]["passed"]:
        raise SystemExit("the validation checks did not pass")
    plan = {}
    for key in KEYS:
        if not any(report["changed"][key][arm][sharing] for arm in ARMS for sharing in SHARINGS):
            continue
        plan[key] = {arm: _unique([report["selection"][key][arm][s] for s in (ARMS[arm][3], *SHARINGS)]
                                  + [frozen_selection(arm, key)[s] for s in SHARINGS]) for arm in ARMS}
    return plan


def _run(name: str, current: dict, stage_dir: Path, test: bool) -> None:
    spec_path = stage_dir / f"{name}.json"
    spec_path.write_text(json.dumps(current, indent=2) + "\n")
    if not _smoke() and E116._complete(current, stage_dir / E116._digest(current)):
        print(f"[{name}] complete, not re-run", flush=True)
        return
    environment = dict(os.environ, R4D_SPEC=str(spec_path), R4D_OUT=str(stage_dir),
                       R4D_SHARD="0/30" if _smoke() else "0/1")
    environment.pop("R4D_ALLOW_TEST", None)
    if test:
        environment["R4D_ALLOW_TEST"] = "1"
    print(f"[{name}] running {spec_path}", flush=True)
    subprocess.run([sys.executable, "-u", str(HERE / "e59_unknown_alignment.py")], env=environment, check=True)
    if not _smoke() and not E116._complete(current, stage_dir / E116._digest(current)):
        raise RuntimeError(f"{name} finished without every sample")


def cmd_run(split: str) -> None:
    stage_dir = _out() / split
    stage_dir.mkdir(parents=True, exist_ok=True)
    if split == "val":
        for key in KEYS:
            for arm in ARMS:
                _run(f"{key}_{arm}", spec(arm, key, "val", validation_configs(arm)), stage_dir, test=False)
    elif split == "test":
        if _smoke():
            raise SystemExit("the code-path check does not touch test")
        plan = test_plan()
        if not plan:
            print("[test] no selection changed on validation; nothing is run on test", flush=True)
        for key, arms in plan.items():
            for arm, configs in arms.items():
                _run(f"{key}_{arm}", spec(arm, key, "test", configs), stage_dir, test=True)
    else:
        raise SystemExit("split must be val or test")


# ---------------------------------------------------------------- analysis


def _rows(split: str, key: str, arm: str) -> list:
    stage_dir = _out() / split
    current = json.loads((stage_dir / f"{key}_{arm}.json").read_text())
    return E116._rows(stage_dir / E116._digest(current))


def expand(rows: list, arm: str) -> list:
    """One outcome per scored setting (``<sharing>/<scales>,<width>``) and the pipeline's own (``base``)."""

    name, _, base_key, _ = ARMS[arm]
    out = []
    for row in rows:
        outcome = row["variants"].get(name) or {}
        extras = outcome.get("extras") or {}
        variants = {}
        if extras:
            pose = ({k: outcome.get(k) for k in POSE_KEYS} if arm == "rooted4d"
                    else {k: extras[base_key].get(k) for k in POSE_KEYS})
            variants["base"] = dict(pose, **extras[base_key])
            for config, scores in extras["by_config"].items():
                variants[config] = dict(pose, **scores)
        for value in variants.values():
            value["succeeded"] = all(value.get(k) is not None and np.isfinite(value[k])
                                     for k in ("heldout_cmr_mm", "heldout_tee_mm"))
        out.append({"sample": row["sample"], "identity": row["identity"], "variants": variants})
    return out


def _vertex_spacing(key: str) -> dict | None:
    """Nearest-neighbour distances on the benchmark's mean training template, for reading the widths."""

    try:
        from rooted4d.experiments.benchmark_eval import sample_paths

        frozen, _ = E116._frozen(key)
        templates = []
        for path in sample_paths(Path(frozen["benchmark"]), "train")[:40]:
            with np.load(path, allow_pickle=True) as blob:
                templates.append(np.asarray(blob["template_vertices"], dtype=np.float64))
        mean = np.mean(templates, axis=0)
        distance = np.linalg.norm(mean[:, None] - mean[None], axis=-1)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.min(axis=1)
        return {"median_mm": float(np.median(nearest)), "min_mm": float(nearest.min()),
                "max_mm": float(nearest.max()), "vertices": int(len(mean))}
    except Exception as error:  # the spacing is context, not a result
        return {"error": f"{type(error).__name__}: {error}"}


def analyze_val() -> dict:
    stage = _load("e62_stage_b")
    report = {"experiment": "E124", "protocol": PROTOCOL, "split": "val", "post_hoc": True,
              "rule": "E116's: sum of the median held-out CMR and TEE errors, per pipeline, field and primary",
              "widths_mm": list(WIDTHS), "new_widths_mm": list(NEW_WIDTHS), "selection": {}, "frozen": {},
              "changed": {}, "at_lower_edge": {}, "by_width": {}, "no_field": {}, "vertex_spacing": {},
              "check": {"arms": {}}}
    passed = True
    for key in KEYS:
        for block in ("selection", "frozen", "changed", "at_lower_edge", "by_width", "no_field"):
            report[block][key] = {}
        report["vertex_spacing"][key] = _vertex_spacing(key)
        for arm in ARMS:
            rows = expand(_rows("val", key, arm), arm)
            names = [E116._name(c) for sharing in SHARINGS for c in GRID[sharing]]
            scores = {n: stage.score(rows, n, "sum") for n in names}
            selection, by_width = {}, {}
            for sharing in SHARINGS:
                candidates = {n: v for n, v in scores.items() if n.startswith(sharing + "/") and np.isfinite(v)}
                selection[sharing] = E116._parse(min(candidates, key=candidates.get))
                by_width[sharing] = {}
                for width in WIDTHS:
                    at = {n: v for n, v in candidates.items()
                          if E116._parse(n)[3] == width and n != E116._name(ZERO[sharing])}
                    best = min(at, key=at.get)
                    by_width[sharing][f"{width:g}"] = {"sum": at[best], "setting": E116._parse(best)}
            frozen = frozen_selection(arm, key)
            stored = stored_scores(arm, key)
            shared_names = [n for n in names if n in stored]
            drift = max(abs(scores[n] - stored[n]) for n in shared_names)
            gaps = [value["attachment_residual_mm"] for row in rows for name, value in row["variants"].items()
                    if name != "base" and value["succeeded"]] if arm == "rooted4d" else [0.0]
            failures = sum(1 for row in rows if not row["variants"].get("base", {}).get("succeeded"))
            check = {"settings_compared_with_stored": len(shared_names), "max_score_difference_mm": float(drift),
                     "max_gap_any_setting_mm": float(max(gaps)), "failed_fits": int(failures),
                     "passed": bool(drift <= TOLERANCE_MM and max(gaps) <= GAP_LIMIT_MM and failures == 0
                                    and len(shared_names) == len(stored))}
            passed &= check["passed"]
            report["selection"][key][arm] = selection
            report["frozen"][key][arm] = frozen
            report["changed"][key][arm] = {s: E116._name(selection[s]) != E116._name(frozen[s]) for s in SHARINGS}
            report["at_lower_edge"][key][arm] = {s: selection[s][3] == WIDTHS[0] and E116._name(selection[s]) !=
                                                 E116._name(ZERO[s]) for s in SHARINGS}
            report["by_width"][key][arm] = by_width
            report["no_field"][key][arm] = scores[E116._name(ZERO["shared"])]
            report["check"]["arms"][f"{key}/{arm}"] = check
            print(f"[val/{key}/{arm}] selected {selection} | frozen {frozen} | by width "
                  + str({s: {w: round(v['sum'], 4) for w, v in by_width[s].items()} for s in SHARINGS})
                  + f" | check {check}", flush=True)
    report["check"]["passed"] = bool(passed)
    report["any_change"] = bool(any(report["changed"][k][a][s] for k in KEYS for a in ARMS for s in SHARINGS))
    return report


def analyze_test() -> dict:
    stage = _load("e62_stage_b")
    paired_endpoint = _load("e115_recent_fusion").paired_endpoint
    validation = json.loads((REPORTS / "E124_val.json").read_text())
    plan = test_plan()
    report = {"experiment": "E124", "protocol": PROTOCOL, "split": "test", "post_hoc": True,
              "statistic": "E62, %d identity resamples, seed %d" % (stage.RESAMPLES, stage.SEED),
              "ran": bool(plan), "benchmarks": {}, "check": {"arms": {}}}
    passed = True
    for key in plan:
        merged = {}
        named = {}
        for arm in ARMS:
            rows = expand(_rows("test", key, arm), arm)
            new, frozen = validation["selection"][key][arm], frozen_selection(arm, key)
            for row in rows:
                target = merged.setdefault(row["sample"], {"identity": row["identity"], "variants": {}})
                target["variants"][BASE_NAMES[arm]] = row["variants"].get("base", {"succeeded": False})
                for sharing in SHARINGS:
                    for label, config in (("new", new[sharing]), ("frozen", frozen[sharing])):
                        target["variants"][f"{BASE_NAMES[arm]} + {sharing} field, {label}"] = row["variants"].get(
                            E116._name(config), {"succeeded": False})
            named[arm] = {"new": new, "frozen": frozen}
            # The frozen settings against the stored test rows of E116 (Rooted4D) or E119 (late fusion).
            if arm == "rooted4d":
                e116 = _results() / "e116" / "test"
                stored = E116._rows(e116 / json.loads((e116 / "index.json").read_text())[f"{key}/full"])
            else:
                stored = E116._rows(E119._out() / "test" / E119._index("test")[key])
            reference = {r["sample"]: ((r["variants"].get(ARMS[arm][0]) or {}).get("extras") or {}) for r in stored}
            ours = {r["sample"]: ((r["variants"].get(ARMS[arm][0]) or {}).get("extras") or {})
                    for r in _rows("test", key, arm)}
            differences = []
            for sample, extras in ours.items():
                theirs = reference.get(sample) or {}
                if not (extras and theirs):
                    differences.append(np.inf)
                    continue
                base_key = ARMS[arm][2]
                differences += [abs(extras[base_key][k] - theirs[base_key][k]) for k in ("heldout_cmr_mm", "heldout_tee_mm")]
                for sharing in SHARINGS:
                    config = E116._name(frozen[sharing])
                    if config in theirs["by_config"]:
                        differences += [abs(extras["by_config"][config][k] - theirs["by_config"][config][k])
                                        for k in ("heldout_cmr_mm", "heldout_tee_mm")]
            check = {"max_abs_difference_mm": float(max(differences)),
                     "passed": bool(max(differences) <= TOLERANCE_MM)}
            report["check"]["arms"][f"{key}/{arm}"] = check
            passed &= check["passed"]
        rows = list(merged.values())
        names = sorted({n for r in rows for n in r["variants"]})
        medians = {n: E116._medians(rows, n) for n in names}
        rooted, late = BASE_NAMES["rooted4d"], BASE_NAMES["late_fusion"]
        comparisons = []
        for label in ("new", "frozen"):
            comparisons += [
                (f"{rooted} + shared field, {label}", rooted), (f"{rooted} + session field, {label}", rooted),
                (f"{late} + session field, {label}", late), (f"{late} + shared field, {label}", late),
                (f"{rooted} + shared field, {label}", f"{rooted} + session field, {label}"),
                (f"{rooted} + shared field, {label}", f"{late} + session field, {label}"),
                (f"{rooted} + session field, {label}", f"{late} + session field, {label}")]
        for arm in ARMS:
            for sharing in SHARINGS:
                comparisons.append((f"{BASE_NAMES[arm]} + {sharing} field, new",
                                    f"{BASE_NAMES[arm]} + {sharing} field, frozen"))
        differences = {}
        for first, second in comparisons:
            comparison = stage.paired(rows, first, second)
            comparison["rotation_deg"] = paired_endpoint(rows, first, second, "rotation_deg", stage)
            differences[f"{first} minus {second}"] = comparison
        report["benchmarks"][key] = {"settings": named, "medians": medians, "differences": differences}
        for label, comparison in differences.items():
            print(f"[test/{key}] {label}: " + "; ".join("%s %+.3f [%+.3f, %+.3f]" % (
                k, comparison[k]["observed"], comparison[k]["lower"], comparison[k]["upper"])
                for k in ("sum", "cmr", "tee")), flush=True)
    report["check"]["passed"] = bool(passed)
    return report


def _results() -> Path:
    return Path(os.environ["R4D_RESULTS"])


def cmd_analyze(split: str) -> None:
    report = analyze_val() if split == "val" else analyze_test()
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"E124_{split}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", out, "| checks passed:", report["check"]["passed"])
    if split == "val":
        print("any selection changed:", report["any_change"])


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    {"run": cmd_run, "analyze": cmd_analyze}[command](*arguments)
