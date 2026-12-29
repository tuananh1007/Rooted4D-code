"""E128: composites that keep the valve donor's nonplanar annulus (post hoc).

Protocol: ``Docs/E128_NONPLANAR_ANNULUS_PROTOCOL_2026-12-28.md``. E108's clocked pool, configurations, seeds and
pairing; the shared ring takes the mapped valve ring's height above the chamber ring's plane. The generator's files
are not changed: this driver wraps ``combine_donors`` in memory while it builds.
``build`` needs E108's pool (``e108_clocked_composites.py pool``); ``run`` also needs R4D_RESULTS, the results root
that holds E100's rows.

    python e128_nonplanar_annulus.py build <key>     -> data/derived/e128-<key> and results/benchmark/E128/E128_gate_<key>.json
    R4D_E128_OUT=<dir> python e128_nonplanar_annulus.py run <key>       (validation, selection, test)
    R4D_E128_OUT=<dir> python e128_nonplanar_annulus.py analyze         -> results/benchmark/E128/E128_test.json
    python e128_nonplanar_annulus.py self-check      (two synthetic donors; no data)
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = "Docs/E128_NONPLANAR_ANNULUS_PROTOCOL_2026-12-28.md"
REPORTS = Path(os.environ.get("R4D_E128_REPORTS", "results/benchmark/E128"))
#: key -> (E108's configuration, the E100 benchmark whose ids and pairing it must share)
KEYS = {"v4n96p": ("v4n96a", "v4n96o"), "v3n96p": ("v3n96a", "v3n96o")}
IDENTITY = [2.0 ** k for k in range(-6, 7)]
SESSION = [2.0 ** k for k in range(-4, 7)] + [12.0]
DEFAULT_SESSION = 12.0


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E116 = _load("e116_residual_field")
STAGE = _load("e62_stage_b")


def benchmark(key: str) -> str:
    return f"data/derived/e128-{key}"


def off_plane(ring: np.ndarray) -> float:
    centred = ring - ring.mean(axis=0)
    return float(np.linalg.svd(centred, compute_uv=False)[-1] / math.sqrt(len(ring)))


# ---------------------------------------------------------------- composite


def nonplanar(original):
    """``combine_donors`` with the valve ring's height added to the shared ring."""

    from rooted4d.geometry import make_toy_complex
    from rooted4d.geometry.interface_modes import constraint_modes
    from rooted4d.synthetic import donors as D

    def combine(heart, valve, n_annulus=None, **options):
        composite = original(heart, valve, n_annulus, **options)
        fixture = make_toy_complex(n_annulus=n_annulus)
        annulus, chamber = fixture.groups["annulus"], fixture.groups["cmr_visible"]
        source = valve.vertices
        if options.get("orient_valve"):
            source = D.oriented_valve_vertices(heart.vertices, source, annulus, np.setdiff1d(chamber, annulus),
                                               fixture.groups["leaflet_free"])
        target = heart.vertices[annulus]
        rotation, scale = D._similarity_transform(source[annulus], target)
        mapped = scale * ((source[annulus] - source[annulus].mean(axis=0)) @ rotation.T)
        normal = np.linalg.svd(target - target.mean(axis=0))[2][-1]
        height = mapped @ normal
        height = height - height.mean()
        # The chamber follows by the harmonic extension of the ring's displacement, with the apex fixed.
        apex = np.setdiff1d(chamber, annulus)[-1]
        fixed = np.sort(np.append(annulus, apex))
        modes, boundary, interior = constraint_modes(heart.vertices, _chamber_faces(fixture), chamber, fixed)
        value = {int(v): h for v, h in zip(annulus, height)}
        value[int(apex)] = 0.0
        field = modes @ np.array([value[int(v)] for v in boundary])
        composite[np.concatenate([boundary, interior])] += field[:, None] * normal
        return composite

    return combine


def _chamber_faces(fixture) -> np.ndarray:
    return np.asarray(fixture.faces["chamber"], dtype=np.int64)


def cmd_build(key: str) -> None:
    from rooted4d.synthetic import dataset_builder
    from rooted4d.synthetic.config import load_config

    source, original_key = KEYS[key]
    root = Path(benchmark(key))
    if not root.exists():
        dataset_builder.combine_donors = nonplanar(dataset_builder.combine_donors)
        dataset_builder.build_semisynthetic_dataset(
            load_config(Path("Codes/configs/e108") / f"{source}.yaml"), root)
    gate(key, original_key)


def gate(key: str, original_key: str) -> None:
    from rooted4d.geometry import make_toy_complex

    e108 = _load("e108_clocked_composites")
    groups = make_toy_complex(n_annulus=96).groups
    chamber = np.setdiff1d(groups["cmr_visible"], groups["annulus"])
    report, ok = {"experiment": "E128", "protocol": PROTOCOL, "key": key, "splits": {}}, True
    for split in ("train", "val", "test"):
        new, old = e108._manifest(benchmark(key), split), e108._manifest(f"data/derived/e100-{original_key}", split)
        same = [[(r["sample_id"], r["whole_heart_donor_id"], r["valve_donor_id"]) for r in m] for m in (new, old)]
        heights, planes = [], []
        for record in new:
            with np.load(Path(benchmark(key)) / record["relative_path"]) as blob:
                template = blob["template_vertices"]
            ring = template[groups["annulus"]]
            axis = template[chamber[-1]] - ring.mean(axis=0)
            heights.append(float(((template[groups["leaflet_free"]] - ring.mean(axis=0)) @ axis).mean()
                                 / np.linalg.norm(axis)))
            planes.append(off_plane(ring))
        entry = {"samples": len(new), "same_ids_and_pairing": same[0] == same[1],
                 "lowest_free_edge_height_mm": min(heights),
                 "ring_off_plane_rms_mm": {"median": float(np.median(planes)), "min": min(planes), "max": max(planes)}}
        ok &= entry["same_ids_and_pairing"] and min(heights) > 0 and entry["ring_off_plane_rms_mm"]["median"] > 1.0
        report["splits"][split] = entry
        print(key, split, entry, flush=True)
    report["passed"] = bool(ok)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"E128_gate_{key}.json").write_text(json.dumps(report, indent=2) + "\n")
    if not ok:
        raise SystemExit("the gate failed")


# ---------------------------------------------------------------- fits


def _run(key: str, stage: str, split: str, variants: list) -> list:
    frozen = json.loads(next((E116._results() / "e100" / KEYS[key][1] / "round1").glob("*/spec.json")).read_text())
    out = Path(os.environ["R4D_E128_OUT"]) / key / stage
    out.mkdir(parents=True, exist_ok=True)
    spec = {"experiment": "E128", "protocol": PROTOCOL, "key": key, "round": stage, "benchmark": benchmark(key),
            "split": split, "start": frozen["start"], "models": frozen["models"],
            "base_config": frozen["base_config"], "variants": variants}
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


def cmd_run(key: str) -> None:
    arms = {"joint": "rooted4d_full", "cmr_only": "cmr_only", "tee_only": "tee_only"}
    rows = _run(key, "identity", "val", [
        {"name": f"{space}/{arm}/w={w:g}", "arm": arms[arm], "model": space, "overrides": {"identity_prior_weight": w}}
        for space in "GS" for arm in arms for w in IDENTITY])
    score = {arm: (lambda n, rule=rule: STAGE.score(rows, n, rule))
             for arm, rule in (("joint", "sum"), ("cmr_only", "cmr"), ("tee_only", "tee"))}
    identity = {f"{space}/{arm}": min(IDENTITY, key=lambda w: score[arm](f"{space}/{arm}/w={w:g}"))
                for space in "GS" for arm in arms}
    selection = {"identity": identity, "identity_scores": {
        f"{s}/{a}": {f"{w:g}": score[a](f"{s}/{a}/w={w:g}") for w in IDENTITY} for s in "GS" for a in arms}}
    print(key, "identity", identity, flush=True)
    rows = _run(key, "session", "val", [
        {"name": f"{space}/joint/bs={b:g}", "arm": "rooted4d_full", "model": space,
         "overrides": {"identity_prior_weight": identity[f"{space}/joint"], "session_prior_weight": b}}
        for space in "GS" for b in SESSION])
    selection["session"], selection["session_detail"] = {}, {}
    for space in "GS":
        scores = {b: STAGE.score(rows, f"{space}/joint/bs={b:g}", "sum") for b in SESSION}
        best = min(scores, key=scores.get)
        detail = {"scores": {f"{b:g}": v for b, v in scores.items()}, "best": best}
        chosen = DEFAULT_SESSION
        if best != DEFAULT_SESSION:
            detail["best_minus_default"] = STAGE.paired(
                rows, f"{space}/joint/bs={best:g}", f"{space}/joint/bs={DEFAULT_SESSION:g}")["sum"]
            if detail["best_minus_default"]["upper"] < 0:
                chosen = best
        selection["session"][space], selection["session_detail"][space] = chosen, detail
    print(key, "session", selection["session"], flush=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"E128_selection_{key}.json").write_text(json.dumps(selection, indent=2, default=float) + "\n")
    single = {s: {"cmr": {"identity_prior_weight": identity[f"{s}/cmr_only"]},
                  "tee": {"identity_prior_weight": identity[f"{s}/tee_only"]}} for s in "GS"}
    _run(key, "test", "test", [
        variant for s in "GS" for variant in (
            {"name": f"{s}/joint", "arm": "rooted4d_full", "model": s,
             "overrides": {"identity_prior_weight": identity[f"{s}/joint"],
                           "session_prior_weight": selection["session"][s]}},
            {"name": f"{s}/independent", "arm": "late_fusion", "model": s,
             "options": {"modality_overrides": single[s]}})]
         + [{"name": "S/late_fusion_trajectory", "arm": "late_fusion_trajectory", "model": "S",
             "options": {"modality_overrides": single["S"]}}])


def interaction(rows: list) -> dict:
    """(G joint - G independent) - (S joint - S independent) in the error sum (E127's statistic)."""

    arms = [[STAGE.per_identity(rows, a, k)[1] for k in ("heldout_cmr_mm", "heldout_tee_mm")]
            for a in ("G/joint", "G/independent", "S/joint", "S/independent")]
    n = len(arms[0][0])

    def statistic(t):
        g, g0, s, s0 = [STAGE.sum_of_medians(c[t], e[t]) for c, e in arms]
        return (g - g0) - (s - s0), g - g0, s - s0

    rng = np.random.default_rng(STAGE.SEED)
    draws = np.array([statistic(rng.integers(0, n, size=n)) for _ in range(STAGE.RESAMPLES)])
    observed = statistic(np.arange(n))
    return {label: {"observed": float(observed[i]), "lower": float(np.percentile(draws[:, i], 2.5)),
                    "upper": float(np.percentile(draws[:, i], 97.5))}
            for i, label in enumerate(("interaction", "global", "structured"))}


def cmd_analyze() -> None:
    endpoint = _load("e115_recent_fusion").paired_endpoint
    report = {"experiment": "E128", "protocol": PROTOCOL, "benchmarks": {},
              "statistic": "E62, %d identity resamples, seed %d" % (STAGE.RESAMPLES, STAGE.SEED)}
    for key in KEYS:
        spec = json.loads((Path(os.environ["R4D_E128_OUT"]) / key / "test" / "spec.json").read_text())
        rows = E116._rows(Path(os.environ["R4D_E128_OUT"]) / key / "test" / E116._digest(spec))
        assert len(rows) == 60
        target = REPORTS / "rows" / f"{key}_test"
        target.mkdir(parents=True, exist_ok=True)
        (target / "shard_000_of_001.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (target / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
        entry = {"medians": {a: E116._medians(rows, a) for a in rows[0]["variants"]},
                 "interaction": interaction(rows), "paired": {}}
        for a, b in (("S/joint", "G/joint"), ("S/joint", "S/independent"), ("G/joint", "G/independent"),
                     ("S/independent", "G/independent"), ("S/joint", "S/late_fusion_trajectory")):
            c = STAGE.paired(rows, a, b)
            for e in ("phase_map_cycles", "rotation_deg", "translation_mm", "attachment_residual_mm"):
                c[e] = endpoint(rows, a, b, e, STAGE)
            entry["paired"][f"{a} - {b}"] = c
        report["benchmarks"][key] = entry
        print(key, {a: [round(m[k], 3) for k in ("heldout_cmr_mm", "heldout_tee_mm", "attachment_residual_mm",
                                                  "phase_map_cycles", "rotation_deg")] + [m["failures"]]
                    for a, m in entry["medians"].items()})
        print("  interaction", {k: [round(x, 3) for x in v.values()] for k, v in entry["interaction"].items()})
        for name, c in entry["paired"].items():
            print("  ", name, {e: [round(c[e][k], 4) for k in ("observed", "lower", "upper")]
                               for e in ("sum", "cmr", "tee", "phase_map_cycles", "rotation_deg")})
    b = report["benchmarks"]
    report["expectations"] = {
        "P1_interaction": {k: b[k]["interaction"]["interaction"]["lower"] > 0 for k in KEYS},
        "P2_structured_joint_lower": {k: b[k]["paired"]["S/joint - G/joint"]["sum"]["upper"] < 0 for k in KEYS},
        "P3_phase_lower_than_late_fusion": {
            k: b[k]["paired"]["S/joint - S/late_fusion_trajectory"]["phase_map_cycles"]["upper"] < 0 for k in KEYS}}
    print(report["expectations"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "E128_test.json").write_text(json.dumps(report, indent=2) + "\n")


def cmd_self_check() -> None:
    """The wrapped composite against the original on two synthetic donors with a saddle-shaped valve ring."""

    from dataclasses import replace

    from rooted4d.geometry import make_toy_complex
    from rooted4d.synthetic import donors as D

    fixture = make_toy_complex(n_annulus=96)
    hearts, valves = D.make_procedural_donors(1, 3, 3, 96)
    ring = fixture.groups["annulus"]
    heart, valve = hearts[0], valves[0]
    flat = heart.vertices.copy()
    centred = flat[ring] - flat[ring].mean(axis=0)
    normal = np.linalg.svd(centred)[2][-1]
    flat[ring] -= np.outer(centred @ normal, normal)
    heart = replace(heart, vertices=flat)
    bent = valve.vertices.copy()
    bent[ring] += np.outer(4.0 * np.cos(2 * 2 * np.pi * np.arange(96) / 96), normal)
    valve = replace(valve, vertices=bent)
    before = D.combine_donors(heart, valve, 96, orient_valve=True)
    after = nonplanar(D.combine_donors)(heart, valve, 96, orient_valve=True)
    chamber, free = fixture.groups["cmr_visible"], fixture.groups["leaflet_free"]
    lower = np.setdiff1d(chamber, ring)
    assert off_plane(before[ring]) < 1e-9 < 1.0 < off_plane(after[ring])
    assert np.abs(after[free] - before[free]).max() == 0.0
    assert np.abs(after[lower[-1]] - before[lower[-1]]).max() < 1e-12
    moved = np.abs((after - before)[lower[:-1]] @ normal)
    assert 0.0 < moved.max() < np.abs((after - before)[ring] @ normal).max()
    assert np.abs(np.cross(after[ring] - before[ring], normal)).max() < 1e-9
    print("self-check passed: ring off plane %.2f -> %.2f mm RMS, lower ring moves up to %.2f mm"
          % (off_plane(before[ring]), off_plane(after[ring]), moved.max()))


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    {"build": cmd_build, "run": cmd_run, "analyze": cmd_analyze, "self-check": cmd_self_check}[command](*arguments)
