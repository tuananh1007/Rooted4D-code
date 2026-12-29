"""E127: the residual field on the global-basis joint fit, and the representation interaction (post hoc).

Protocol: ``Docs/E127_GLOBAL_BASIS_FIELD_PROTOCOL_2026-12-28.md``. E116's arm and grid on ``G/joint`` instead of
``S/joint``; the structured side is E116's stored test rows.

    R4D_RESULTS=<results root> R4D_E127_OUT=<dir> python e127_global_field.py run val <key>
    python e127_global_field.py analyze val       -> results/benchmark/E127/E127_val.json
    ... run test <key> ; analyze test             -> results/benchmark/E127/E127_test.json
    python e127_global_field.py interaction       -> results/benchmark/E127/E127_interaction.json (stored rows only)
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
PROTOCOL = "Docs/E127_GLOBAL_BASIS_FIELD_PROTOCOL_2026-12-28.md"
REPORTS = Path(os.environ.get("R4D_E127_REPORTS", "results/benchmark/E127"))
KEYS = ("v4n96o", "v3n96o")
GLOBAL = "G/joint"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E116 = _load("e116_residual_field")
STAGE = _load("e62_stage_b")


def _out() -> Path:
    return Path(os.environ["R4D_E127_OUT"])


def _global(key: str) -> tuple[dict, dict]:
    frozen, _ = E116._frozen(key)
    return frozen, next(v for v in frozen["variants"] if v["name"] == GLOBAL)


def spec(key: str, split: str) -> dict:
    frozen, variant = _global(key)
    if split == "val":
        configs = E116.GRID
    else:
        report = json.loads((REPORTS / "E127_val.json").read_text())
        if not report["check"]["passed"]:
            raise SystemExit("the validation checks did not pass")
        configs = [report["selection"][key][E116.OURS[s]] for s in ("shared", "session")]
    # The variant keeps E116's name so that E116's analysis code reads it; the model is the global basis.
    return {"experiment": "E127", "protocol": PROTOCOL, "key": key, "benchmark": frozen["benchmark"], "split": split,
            "start": frozen["start"], "models": {"G": frozen["models"]["G"]}, "base_config": frozen["base_config"],
            "variants": [{"name": E116.OURS["shared"], "arm": "rooted4d_residual_field", "model": "G",
                          "overrides": variant["overrides"], "options": {"configs": configs}}]}


def cmd_run(split: str, key: str) -> None:
    stage_dir = _out() / split
    stage_dir.mkdir(parents=True, exist_ok=True)
    current = spec(key, split)
    path = stage_dir / f"{key}.json"
    path.write_text(json.dumps(current, indent=2) + "\n")
    if E116._complete(current, stage_dir / E116._digest(current)):
        print("complete, not re-run")
        return
    environment = dict(os.environ, R4D_SPEC=str(path), R4D_OUT=str(stage_dir), R4D_SHARD="0/1")
    environment.pop("R4D_ALLOW_TEST", None)
    if split == "test":
        environment["R4D_ALLOW_TEST"] = "1"
    subprocess.run([sys.executable, "-u", str(HERE / "e59_unknown_alignment.py")], env=environment, check=True)
    if not E116._complete(current, stage_dir / E116._digest(current)):
        raise RuntimeError("finished without every sample")


def _rows(split: str, key: str) -> list:
    current = json.loads((_out() / split / f"{key}.json").read_text())
    return E116._rows(_out() / split / E116._digest(current))


def _validation_reference(key: str) -> tuple[list, str]:
    """E100's validation rows of the global joint fit at its frozen weights."""

    wanted = _global(key)[1]["overrides"]
    for path in sorted((E116._results() / "e100" / key).glob("session*/*/spec.json")):
        stored = json.loads(path.read_text())
        for variant in stored["variants"]:
            if stored["split"] == "val" and variant["name"].startswith("G/joint/") and variant["overrides"] == wanted:
                return E116._rows(path.parent), variant["name"]
    raise FileNotFoundError(f"no validation rows of the frozen global joint fit for {key}")


def analyze_val() -> dict:
    report = {"experiment": "E127", "protocol": PROTOCOL, "split": "val", "selection": {}, "at_grid_edge": {},
              "scores": {}, "check": {"arms": {}}}
    for key in KEYS:
        raw = _rows("val", key)
        rows = E116._expanded(raw)
        scores = {E116._name(c): STAGE.score(rows, f"R4D+GP/{E116._name(c)}", "sum") for c in E116.GRID}
        chosen = {variant: E116._parse(min((n for n, v in scores.items() if n.startswith(sharing + "/")
                                            and np.isfinite(v)), key=scores.get))
                  for sharing, variant in E116.OURS.items()}
        reference, name = _validation_reference(key)
        report["check"]["arms"][key] = E116._rooted_check(raw, reference, name, with_pose=False)
        report["selection"][key], report["scores"][key] = chosen, scores
        report["at_grid_edge"][key] = {v: E116._edges(c) for v, c in chosen.items()}
        print(key, chosen, {v: round(scores[E116._name(c)], 4) for v, c in chosen.items()}, "no field",
              round(scores[E116._name(E116.GRID[0])], 4), report["at_grid_edge"][key], report["check"]["arms"][key])
    report["check"]["passed"] = all(c["passed"] for c in report["check"]["arms"].values())
    return report


def _merged(first: list, second: list, names: dict) -> list:
    """One row per sample with arms renamed: ``names`` maps new name -> (0 or 1, old name)."""

    other = {r["sample"]: r for r in second}
    return [dict(r, variants={new: (r, other[r["sample"]])[side]["variants"][old]
                              for new, (side, old) in names.items()}) for r in first]


def analyze_test() -> dict:
    selection = json.loads((REPORTS / "E127_val.json").read_text())["selection"]
    structured_choice = json.loads((E116.REPORTS / "E116_val.json").read_text())["selection"]
    endpoint = _load("e115_recent_fusion").paired_endpoint
    report = {"experiment": "E127", "protocol": PROTOCOL, "split": "test", "selection": selection,
              "statistic": "E62, %d identity resamples, seed %d" % (STAGE.RESAMPLES, STAGE.SEED), "benchmarks": {},
              "check": {"arms": {}}}
    for key in KEYS:
        raw = _rows("test", key)
        _, frozen_dir = E116._frozen(key)
        report["check"]["arms"][key] = E116._rooted_check(raw, E116._rows(frozen_dir), GLOBAL, with_pose=True)
        ours = E116._expanded(raw, selection[key])
        stored = E116._expanded(E116._rows(E116.REPORTS / "rows" / f"{key}_test"), structured_choice[key])
        frozen = {r["sample"]: r["variants"] for r in E116._rows(frozen_dir)}
        rows = _merged(ours, stored, {"G+shared": (0, "R4D+GP"), "G+session": (0, "R4D+GP-session"),
                                      "S+shared": (1, "R4D+GP"), "S+session": (1, "R4D+GP-session")})
        for row in rows:
            row["variants"].update({"G": frozen[row["sample"]][GLOBAL], "S": frozen[row["sample"]]["S/joint"]})
        entry = {"medians": {arm: E116._medians(rows, arm) for arm in rows[0]["variants"]}, "paired": {}}
        for a, b in (("S", "G"), ("S+shared", "G+shared"), ("S+session", "G+session"), ("G+shared", "G"),
                     ("G+session", "G"), ("S+shared", "G+session")):
            comparison = STAGE.paired(rows, a, b)
            for e in ("phase_map_cycles", "rotation_deg", "translation_mm"):
                comparison[e] = endpoint(rows, a, b, e, STAGE)
            entry["paired"][f"{a} - {b}"] = comparison
        report["benchmarks"][key] = entry
        print(key, report["check"]["arms"][key]["passed"], {a: (round(m["heldout_cmr_mm"], 3), round(
            m["heldout_tee_mm"], 3)) for a, m in entry["medians"].items()})
        for name, c in entry["paired"].items():
            print("  ", name, {e: [round(c[e][k], 3) for k in ("observed", "lower", "upper")]
                               for e in ("sum", "cmr", "tee", "phase_map_cycles", "rotation_deg")})
    report["check"]["passed"] = all(c["passed"] for c in report["check"]["arms"].values())
    size = {k: {n: report["benchmarks"][k]["paired"][n]["sum"]["observed"] for n in ("S - G", "S+shared - G+shared")}
            for k in KEYS}
    report["expectations"] = {
        "P1_field_lowers_global_sum": {k: report["benchmarks"][k]["paired"]["G+shared - G"]["sum"]["upper"] < 0
                                       for k in KEYS},
        "P2_advantage_less_than_half": {k: abs(s["S+shared - G+shared"]) < 0.5 * abs(s["S - G"])
                                        for k, s in size.items()}}
    print(report["expectations"], "checks", report["check"]["passed"])
    return report


def interaction() -> dict:
    """(G joint - G reference) - (S joint - S reference) in the error sum, from stored test rows."""

    def values(rows, arm):
        return [STAGE.per_identity(rows, arm, k)[1] for k in ("heldout_cmr_mm", "heldout_tee_mm")]

    report = {"experiment": "E127", "protocol": PROTOCOL, "statistic":
              "difference of paired differences in the sum of medians, %d identity resamples, seed %d, unadjusted"
              % (STAGE.RESAMPLES, STAGE.SEED), "benchmarks": {}}
    for key, directory in {"v4n96o": "E100/rows/v4n96o_test", "v3n96o": "E100/rows/v3n96o_test",
                           "v4n96a": "E108/rows/v4n96a_test", "v3n96a": "E108/rows/v3n96a_test"}.items():
        rows = E116._rows(Path("results/benchmark") / directory)
        entry = {}
        for name, reference in (("against_independent_fits", "independent"), ("against_selected_soft", "soft_matched")):
            arms = [values(rows, a) for a in ("G/joint", f"G/{reference}", "S/joint", f"S/{reference}")]
            n = len(arms[0][0])

            def statistic(t):
                g, g0, s, s0 = [STAGE.sum_of_medians(c[t], e[t]) for c, e in arms]
                return (g - g0) - (s - s0), g - g0, s - s0

            rng = np.random.default_rng(STAGE.SEED)
            draws = np.array([statistic(rng.integers(0, n, size=n)) for _ in range(STAGE.RESAMPLES)])
            observed = statistic(np.arange(n))
            entry[name] = {label: {"observed": float(observed[i]), "lower": float(np.percentile(draws[:, i], 2.5)),
                                   "upper": float(np.percentile(draws[:, i], 97.5))}
                           for i, label in enumerate(("interaction", "global", "structured"))}
        report["benchmarks"][key] = entry
        print(key, {n: {k: [round(x, 3) for x in v.values()] for k, v in e.items()} for n, e in entry.items()})
    return report


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    if command == "run":
        cmd_run(*arguments)
    else:
        result = interaction() if command == "interaction" else {"val": analyze_val, "test": analyze_test}[arguments[0]]()
        REPORTS.mkdir(parents=True, exist_ok=True)
        target = REPORTS / f"E127_{'interaction' if command == 'interaction' else arguments[0]}.json"
        target.write_text(json.dumps(result, indent=2) + "\n")
        print("wrote", target)
