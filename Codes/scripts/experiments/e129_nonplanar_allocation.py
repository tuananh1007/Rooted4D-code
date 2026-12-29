"""E129: the structured space's mode allocation, chosen again on E128's nonplanar benchmarks (post hoc).

Protocol: ``Docs/E129_NONPLANAR_ALLOCATION_PROTOCOL_2026-12-28.md``. E128's benchmarks, grids, rules and statistics.

    R4D_E128_OUT=<dir> python e129_nonplanar_allocation.py run <key>      (validation, selection, test)
    R4D_E128_OUT=<dir> python e129_nonplanar_allocation.py analyze        -> results/benchmark/E129/E129_test.json

``run`` also needs R4D_RESULTS, the results root that holds E100's rows.
R4D_E128_OUT is this study's output directory (the variable is E128's, whose runner this driver reuses).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("e128_nonplanar_annulus", HERE / "e128_nonplanar_annulus.py")
E128 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E128)
E116, STAGE = E128.E116, E128.STAGE

PROTOCOL = "Docs/E129_NONPLANAR_ALLOCATION_PROTOCOL_2026-12-28.md"
E128_REPORTS, REPORTS = Path("results/benchmark/E128"), Path("results/benchmark/E129")
#: name -> (ring modes, modes per interior); "S" is the paper's allocation, scored in E128
ALLOCATIONS = {"S": (12, 12), "S18": (18, 10), "S24": (24, 8)}


def _run(key: str, stage: str, split: str, variants: list) -> list:
    frozen = json.loads(next((E116._results() / "e100" / E128.KEYS[key][1] / "round1").glob("*/spec.json")).read_text())
    models = {"G": frozen["models"]["G"]}
    for name, (ring, interior) in ALLOCATIONS.items():
        models[name] = {**frozen["models"]["S"], "interface_dim": ring, "interior_dim": interior}
    assert models["S"] == frozen["models"]["S"]
    out = Path(os.environ["R4D_E128_OUT"]) / key / stage
    out.mkdir(parents=True, exist_ok=True)
    spec = {"experiment": "E129", "protocol": PROTOCOL, "key": key, "round": stage, "benchmark": E128.benchmark(key),
            "split": split, "start": frozen["start"], "models": models, "base_config": frozen["base_config"],
            "variants": variants}
    path = out / "spec.json"
    path.write_text(json.dumps(spec, indent=2) + "\n")
    directory = out / E116._digest(spec)
    if not E116._complete(spec, directory):
        environment = dict(os.environ, R4D_SPEC=str(path), R4D_OUT=str(out), R4D_SHARD="0/1")
        environment.pop("R4D_ALLOW_TEST", None)
        if split == "test":
            environment["R4D_ALLOW_TEST"] = "1"
        subprocess.run([sys.executable, "-u", str(HERE / "e59_unknown_alignment.py")], env=environment, check=True)
        if not E116._complete(spec, directory):
            raise RuntimeError(f"{key}/{stage} finished without every sample")
    return E116._rows(directory)


def _grid(space: str, arm: str, label: str) -> list:
    return [{"name": f"{space}/{label}/w={w:g}", "arm": arm, "model": space, "overrides": {"identity_prior_weight": w}}
            for w in E128.IDENTITY]


def _scores(rows: list, space: str, label: str, rule: str) -> dict:
    return {f"{w:g}": STAGE.score(rows, f"{space}/{label}/w={w:g}", rule) for w in E128.IDENTITY}


def _best(scores: dict) -> float:
    return min(E128.IDENTITY, key=lambda w: scores[f"{w:g}"])


def cmd_run(key: str) -> None:
    previous = json.loads((E128_REPORTS / f"E128_selection_{key}.json").read_text())
    rows = _run(key, "allocation", "val", _grid("S18", "rooted4d_full", "joint") + _grid("S24", "rooted4d_full", "joint"))
    scores = {"S": previous["identity_scores"]["S/joint"], **{s: _scores(rows, s, "joint", "sum") for s in ("S18", "S24")}}
    best = {s: min(v.values()) for s, v in scores.items()}
    chosen = min(ALLOCATIONS, key=best.get)
    selection = {"experiment": "E129", "protocol": PROTOCOL, "allocations": ALLOCATIONS, "joint_scores": scores,
                 "best_score": best, "chosen": chosen,
                 "global_best_score": min(previous["identity_scores"]["G/joint"].values())}
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = REPORTS / f"E129_selection_{key}.json"
    print(key, "allocation", {s: round(v, 4) for s, v in best.items()}, "->", chosen, flush=True)
    if chosen == "S":
        report.write_text(json.dumps(selection, indent=2) + "\n")
        print(key, "ends without a test run", flush=True)
        return
    weight = _best(scores[chosen])
    rows = _run(key, "weights", "val",
                _grid(chosen, "cmr_only", "cmr_only") + _grid(chosen, "tee_only", "tee_only")
                + [{"name": f"{chosen}/joint/bs={b:g}", "arm": "rooted4d_full", "model": chosen,
                    "overrides": {"identity_prior_weight": weight, "session_prior_weight": b}} for b in E128.SESSION])
    single = {m: _scores(rows, chosen, f"{m}_only", m) for m in ("cmr", "tee")}
    session = {b: STAGE.score(rows, f"{chosen}/joint/bs={b:g}", "sum") for b in E128.SESSION}
    b_best, b_chosen, detail = min(session, key=session.get), E128.DEFAULT_SESSION, None
    if b_best != E128.DEFAULT_SESSION:
        detail = STAGE.paired(rows, f"{chosen}/joint/bs={b_best:g}",
                              f"{chosen}/joint/bs={E128.DEFAULT_SESSION:g}")["sum"]
        if detail["upper"] < 0:
            b_chosen = b_best
    selection.update(identity={"joint": weight, "cmr_only": _best(single["cmr"]), "tee_only": _best(single["tee"])},
                     single_scores=single, session_scores={f"{b:g}": v for b, v in session.items()},
                     session_best=b_best, session_best_minus_default=detail, session=b_chosen)
    report.write_text(json.dumps(selection, indent=2, default=float) + "\n")
    print(key, "weights", selection["identity"], "session", b_chosen, flush=True)

    def pair(space, joint, session_weight, cmr, tee):
        options = {"modality_overrides": {"cmr": {"identity_prior_weight": cmr}, "tee": {"identity_prior_weight": tee}}}
        return [{"name": f"{space}/joint", "arm": "rooted4d_full", "model": space,
                 "overrides": {"identity_prior_weight": joint, "session_prior_weight": session_weight}},
                {"name": f"{space}/independent", "arm": "late_fusion", "model": space, "options": options},
                {"name": f"{space}/late_fusion_trajectory", "arm": "late_fusion_trajectory", "model": space,
                 "options": options}]

    old, new = previous["identity"], selection["identity"]
    _run(key, "test", "test",
         pair("G", old["G/joint"], previous["session"]["G"], old["G/cmr_only"], old["G/tee_only"])[:2]
         + pair(chosen, new["joint"], b_chosen, new["cmr_only"], new["tee_only"]))
    print(key, "test done", flush=True)


def cmd_analyze() -> None:
    endpoint = E128._load("e115_recent_fusion").paired_endpoint
    report = {"experiment": "E129", "protocol": PROTOCOL, "benchmarks": {},
              "statistic": "E62, %d identity resamples, seed %d" % (STAGE.RESAMPLES, STAGE.SEED)}
    for key in E128.KEYS:
        selection = json.loads((REPORTS / f"E129_selection_{key}.json").read_text())
        chosen = selection["chosen"]
        entry = report["benchmarks"][key] = {"chosen": chosen}
        print(key, "chosen", chosen, ALLOCATIONS[chosen], selection["best_score"], "global", selection["global_best_score"])
        if chosen == "S":
            continue
        out = Path(os.environ["R4D_E128_OUT"]) / key / "test"
        spec = json.loads((out / "spec.json").read_text())
        rows = E116._rows(out / E116._digest(spec))
        assert len(rows) == 60
        stored = {r["sample"]: r for r in E116._rows(E128_REPORTS / "rows" / f"{key}_test")}
        worst = max(abs(r["variants"][a][m] - stored[r["sample"]]["variants"][a][m]) for r in rows
                    for a in ("G/joint", "G/independent") for m in ("heldout_cmr_mm", "heldout_tee_mm"))
        entry["control_largest_difference_mm"] = worst
        print("  control, largest difference from E128's global-basis scores:", worst)
        assert worst < 0.01
        target = REPORTS / "rows" / f"{key}_test"
        target.mkdir(parents=True, exist_ok=True)
        (target / "shard_000_of_001.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (target / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
        # E128's interaction reads "S/...": hand it the chosen allocation under that name.
        renamed = [{**r, "variants": {n.replace(f"{chosen}/", "S/"): v for n, v in r["variants"].items()}} for r in rows]
        entry["medians"] = {a: E116._medians(renamed, a) for a in renamed[0]["variants"]}
        entry["interaction"] = E128.interaction(renamed)
        entry["paired"] = {}
        for a, b in (("S/joint", "G/joint"), ("S/joint", "S/independent"), ("S/independent", "G/independent"),
                     ("S/joint", "S/late_fusion_trajectory")):
            c = STAGE.paired(renamed, a, b)
            for e in ("phase_map_cycles", "rotation_deg", "translation_mm", "attachment_residual_mm"):
                c[e] = endpoint(renamed, a, b, e, STAGE)
            entry["paired"][f"{a} - {b}"] = c
        for a, m in entry["medians"].items():
            print("  ", a, [round(m[k], 3) for k in ("heldout_cmr_mm", "heldout_tee_mm", "attachment_residual_mm",
                                                     "phase_map_cycles", "rotation_deg", "translation_mm")], m["failures"])
        print("   interaction", {k: [round(x, 4) for x in v.values()] for k, v in entry["interaction"].items()})
        for name, c in entry["paired"].items():
            print("  ", name, {e: [round(c[e][k], 4) for k in ("observed", "lower", "upper")] for e in
                               ("sum", "cmr", "tee", "phase_map_cycles", "rotation_deg", "translation_mm",
                                "attachment_residual_mm")})
    b = report["benchmarks"]
    tested = {k: "paired" in v for k, v in b.items()}
    report["expectations"] = {
        "Q1_more_than_12_ring_modes": {k: v["chosen"] != "S" for k, v in b.items()},
        "Q2_structured_joint_lower": {k: tested[k] and v["paired"]["S/joint - G/joint"]["sum"]["upper"] < 0
                                      for k, v in b.items()},
        "Q3_interaction": {k: tested[k] and v["interaction"]["interaction"]["lower"] > 0 for k, v in b.items()}}
    print(report["expectations"])
    (REPORTS / "E129_test.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    {"run": cmd_run, "analyze": cmd_analyze}[command](*arguments)
