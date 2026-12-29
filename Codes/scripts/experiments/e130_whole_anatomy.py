"""E130: whole-anatomy error of Rooted4D and late fusion against two targets, by region (post hoc).

Protocol: ``Docs/E130_WHOLE_ANATOMY_PROTOCOL_2026-12-29.md``. Rooted4D and late fusion are read from stored
parameters. GPMM fusion with registered timing is fitted again at E126's selected setting.

    R4D_RESULTS=<results root> python e130_whole_anatomy.py anatomy [workers]
    R4D_RESULTS=<results root> python e130_whole_anatomy.py distances [workers]
    python e130_whole_anatomy.py modes        (E128's and E129's stored rows; needs no data)
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = "Docs/E130_WHOLE_ANATOMY_PROTOCOL_2026-12-29.md"
REPORTS = Path("results/benchmark/E130")
PHASES = np.linspace(0.0, 1.0, 32, endpoint=False)
RESAMPLES, SEED = 20000, 20260910
ROOTED, LATE, GPMM = "S/joint", "S/late_fusion_trajectory", "GPMM-G/retimed"
SETTING = {"v4n96o": [64.0, 10.0, 1.0], "v3n96o": [32.0, 10.0, 1.0]}
TARGETS = ("session_free", "cmr_session")
REGIONS = ("all", "annulus", "lower", "apex", "free")
_STATE: dict = {}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources() -> dict:
    """name -> directory of stored rows."""

    root = Path(os.environ["R4D_RESULTS"]) / "e100"
    out = {}
    for key in ("v4n96o", "v3n96o"):
        found = [d for d in (root / key / "test").iterdir() if (d / "spec.json").exists()]
        assert len(found) == 1, found
        out[key] = found[0]
    for directory in sorted((root / "v4n96o" / "e92").iterdir()):
        factor = json.loads((directory / "spec.json").read_text())["intervention"]
        if factor["factor"] == "session" and factor["level"] != 1.0:
            out[f"v4n96o, session scale {factor['level']:g}"] = directory
    return out


def _rows(directory: Path) -> list:
    rows = [json.loads(line) for shard in sorted(directory.glob("shard_*.jsonl"))
            for line in shard.read_text().splitlines() if line.strip()]
    assert len({r["sample"] for r in rows}) == len(rows) == 60, (directory, len(rows))
    return rows


def _initialise(spec: dict, gpmm: bool) -> None:
    driver = _load("e59_unknown_alignment")
    root = Path(spec.get("model_benchmark", spec["benchmark"]))
    _STATE.update(driver=driver, spec=spec, structured=driver.build_model(root, spec["models"]["S"])[0],
                  gpmm=driver.build_model(root, spec["models"]["G"])[0] if gpmm else None)


def _rms(positions: np.ndarray, truth: np.ndarray, groups: dict) -> dict:
    squared = ((positions - truth) ** 2).sum(axis=2)
    return {"all": float(np.sqrt(squared.mean())),
            **{g: float(np.sqrt(squared[:, groups[g]].mean())) for g in REGIONS[1:]}}


def _sample(job: tuple) -> dict:
    row, setting = job
    from rooted4d.experiments.fitted_geometry import fitted_trajectory, ring_groups, truth_trajectory
    from rooted4d.geometry.rigid import RigidTransform
    from rooted4d.inference import SolverConfig
    from rooted4d.inference import recent_fusion
    from rooted4d.inference.baselines import parameters_from_record
    from rooted4d.inference.joint import latent_trajectory
    from rooted4d.inference.trajectory_registration import inverse_phase
    from rooted4d.motion import MonotoneCircularPhaseWarp

    spec, model, driver = _STATE["spec"], _STATE["structured"], _STATE["driver"]
    path = Path(spec["benchmark"]) / "samples" / "test" / row["sample"]
    with np.load(path, allow_pickle=True) as blob:
        sample = {k: blob[k] for k in blob.files}
    n = len(sample["template_vertices"])
    groups = ring_groups((n - 1) // 3)
    free_truth = truth_trajectory(sample)(PHASES)
    field = sample["session_static"][None] + np.cos(2 * np.pi * PHASES)[:, None, None] * sample["session_dynamic"][None]
    # The generator adds -field/2 to CMR and +field/2 to TEE.
    truth = {"session_free": free_truth, "cmr_session": free_truth - 0.5 * field}

    base = SolverConfig(**spec["base_config"])
    joint = next(v for v in spec["variants"] if v["name"] == ROOTED)
    config = replace(base, **joint.get("overrides", {}))
    parameters = parameters_from_record(row["variants"][ROOTED]["extras"]["parameters"])
    latent = latent_trajectory(parameters, PHASES, "cmr", model, config)
    rows = model.observation_rows(np.arange(n))
    rooted = {"session_free": fitted_trajectory(parameters, model, config, PHASES, n),
              "cmr_session": model.physical_coordinates(latent)[:, rows, :]}

    extras = row["variants"][LATE]["extras"]
    cmr, tee = parameters_from_record(extras["cmr"]), parameters_from_record(extras["tee"])
    registration = extras["registration"]
    transform = RigidTransform(np.asarray(registration["rotation"]), np.asarray(registration["translation"]))
    warp = MonotoneCircularPhaseWarp(np.asarray(registration["logits"]), offset=registration["offset"])
    late = fitted_trajectory(cmr, model, base, PHASES, n)
    valve = transform.apply(fitted_trajectory(tee, model, base, inverse_phase(warp, PHASES), n))
    late[:, groups["free"]] = valve[:, groups["free"]]

    out = {"sample": row["sample"], "identity": row["identity"], "methods": {
        ROOTED: {t: _rms(rooted[t], truth[t], groups) for t in TARGETS},
        LATE: {t: _rms(late, truth[t], groups) for t in TARGETS}}}
    if setting is not None:
        gmodel = _STATE["gpmm"]
        problem = driver.benchmark_problem(path, gmodel, base)
        alignment, _ = driver._start(spec, problem, gmodel, base)
        scale, width, noise = setting
        fit = recent_fusion.fit_gpmm_fusion(gmodel, problem.observations, alignment, gaussian_scale=scale,
                                            gaussian_width=width, noise=noise, iterations=25,
                                            scale_floor=base.identity_prior_scale_floor, timing="registered",
                                            config=base)
        score = recent_fusion.score_gpmm_fusion(fit, gmodel, problem.observations, problem.truth, base)
        positions = (gmodel.template_physical[None] + recent_fusion.circular_interpolate(
            fit["phases"], fit["deformations"], PHASES))[:, gmodel.observation_rows(np.arange(n)), :]
        out["methods"][GPMM] = {t: _rms(positions, truth[t], groups) for t in TARGETS}
        out["gpmm_check"] = {k: score[k] for k in ("heldout_cmr_mm", "heldout_tee_mm", "phase_map_cycles")}
    return out


def _distances(row: dict) -> dict:
    """E90's two leaflet-to-apex distances at E90's phase, against both targets."""

    from rooted4d.experiments.fitted_geometry import (chamber_volume, fitted_trajectory, ring_groups,
                                                      truth_trajectory)
    from rooted4d.geometry.rigid import RigidTransform
    from rooted4d.inference import SolverConfig
    from rooted4d.inference.baselines import parameters_from_record
    from rooted4d.inference.joint import latent_trajectory
    from rooted4d.inference.trajectory_registration import inverse_phase
    from rooted4d.motion import MonotoneCircularPhaseWarp

    spec, model = _STATE["spec"], _STATE["structured"]
    with np.load(Path(spec["benchmark"]) / "samples" / "test" / row["sample"], allow_pickle=True) as blob:
        sample = {k: blob[k] for k in blob.files}
    total = len(sample["template_vertices"])
    n = (total - 1) // 3
    groups = ring_groups(n)
    truth = truth_trajectory(sample)
    grid = np.linspace(0.0, 1.0, 64, endpoint=False)
    tau = np.array([grid[int(np.argmin([chamber_volume(frame, n) for frame in truth(grid)]))]])
    field = sample["session_static"] + np.cos(2 * np.pi * tau[0]) * sample["session_dynamic"]

    base = SolverConfig(**spec["base_config"])
    joint = next(v for v in spec["variants"] if v["name"] == ROOTED)
    config = replace(base, **joint.get("overrides", {}))
    parameters = parameters_from_record(row["variants"][ROOTED]["extras"]["parameters"])
    rows = model.observation_rows(np.arange(total))
    extras = row["variants"][LATE]["extras"]
    registration = extras["registration"]
    transform = RigidTransform(np.asarray(registration["rotation"]), np.asarray(registration["translation"]))
    warp = MonotoneCircularPhaseWarp(np.asarray(registration["logits"]), offset=registration["offset"])
    late = fitted_trajectory(parameters_from_record(extras["cmr"]), model, base, tau, total)[0]
    valve = transform.apply(fitted_trajectory(parameters_from_record(extras["tee"]), model, base,
                                              inverse_phase(warp, tau), total)[0])
    late[groups["free"]] = valve[groups["free"]]
    geometry = {
        ROOTED: {"session_free": fitted_trajectory(parameters, model, config, tau, total)[0],
                 "cmr_session": model.physical_coordinates(
                     latent_trajectory(parameters, tau, "cmr", model, config))[0, rows, :]},
        LATE: {t: late for t in TARGETS}}
    true = {"session_free": truth(tau)[0], "cmr_session": truth(tau)[0] - 0.5 * field}

    def distance(vertices: np.ndarray, leaflet: str) -> float:
        return float(np.linalg.norm(vertices[groups[f"{leaflet}_free"]].mean(axis=0) - vertices[groups["apex"][0]]))

    leaflets = ("anterior", "posterior")
    return {"sample": row["sample"], "identity": row["identity"],
            "truth": {t: {s: distance(true[t], s) for s in leaflets} for t in TARGETS},
            "methods": {m: {t: {s: abs(distance(geometry[m][t], s) - distance(true[t], s)) for s in leaflets}
                            for t in TARGETS} for m in geometry}}


def _identity(records: list, value) -> np.ndarray:
    grouped: dict = {}
    for record in records:
        grouped.setdefault(record["identity"], []).append(value(record))
    return np.array([np.mean(grouped[i]) for i in sorted(grouped)])


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    draws = np.empty(RESAMPLES)
    for r in range(RESAMPLES):
        t = rng.integers(0, len(a), size=len(a))
        draws[r] = np.median(a[t]) - np.median(b[t])
    return {"observed": float(np.median(a) - np.median(b)), "lower": float(np.percentile(draws, 2.5)),
            "upper": float(np.percentile(draws, 97.5)), "first_lower": int((a < b).sum()), "identities": len(a)}


def cmd_anatomy(workers: str = "16") -> None:
    import multiprocessing as mp

    report = {"experiment": "E130", "protocol": PROTOCOL, "sources": {}, "results": {}, "records": {}}
    for name, directory in sources().items():
        spec = json.loads((directory / "spec.json").read_text())
        rows, setting = _rows(directory), SETTING.get(name)
        with mp.get_context("spawn").Pool(int(workers), initializer=_initialise,
                                          initargs=(spec, setting is not None)) as pool:
            records = pool.map(_sample, [(row, setting) for row in rows], chunksize=1)
        methods = list(records[0]["methods"])
        entry = {"sample_medians": {m: {t: {g: float(np.median([r["methods"][m][t][g] for r in records]))
                                            for g in REGIONS} for t in TARGETS} for m in methods}}
        for other in methods[1:]:
            entry[f"{ROOTED} - {other}"] = {
                t: {g: paired(_identity(records, lambda r: r["methods"][ROOTED][t][g]),
                              _identity(records, lambda r: r["methods"][other][t][g])) for g in REGIONS}
                for t in TARGETS}
        report["sources"][name], report["results"][name] = str(directory), entry
        report["records"][name] = records
        print(name, json.dumps(entry, indent=1), flush=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "E130_anatomy.json").write_text(json.dumps(report, indent=2) + "\n")


def cmd_distances(workers: str = "16") -> None:
    import multiprocessing as mp

    report = {"experiment": "E130", "protocol": PROTOCOL, "results": {}, "records": {}}
    for name, directory in sources().items():
        spec = json.loads((directory / "spec.json").read_text())
        with mp.get_context("spawn").Pool(int(workers), initializer=_initialise, initargs=(spec, False)) as pool:
            records = pool.map(_distances, _rows(directory), chunksize=1)
        entry = {t: {s: {**{m: float(np.median([r["methods"][m][t][s] for r in records])) for m in (ROOTED, LATE)},
                         f"{ROOTED} - {LATE}": paired(_identity(records, lambda r: r["methods"][ROOTED][t][s]),
                                                      _identity(records, lambda r: r["methods"][LATE][t][s])),
                         "target_shift_mm": float(np.median([abs(r["truth"]["cmr_session"][s]
                                                                 - r["truth"]["session_free"][s]) for r in records]))}
                     for s in ("anterior", "posterior")} for t in TARGETS}
        report["results"][name], report["records"][name] = entry, records
        print(name, json.dumps(entry, indent=1), flush=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "E130_distances.json").write_text(json.dumps(report, indent=2) + "\n")


def cmd_modes() -> None:
    def rows(path: str) -> dict:
        return {r["sample"]: r for f in sorted(Path(path).glob("shard_*.jsonl"))
                for r in map(json.loads, f.read_text().splitlines())}

    report = {"experiment": "E130", "protocol": PROTOCOL, "comparison": "18 minus 12 ring modes, error sum, mm"}
    for key in ("v4n96p", "v3n96p"):
        first, second = (rows(f"results/benchmark/{e}/rows/{key}_test") for e in ("E128", "E129"))
        assert set(first) == set(second) and len(first) == 60
        names = {"12": list(next(iter(first.values()))["variants"]), "18": list(next(iter(second.values()))["variants"])}
        report[key] = {"variants": names}
        value = {}
        for label, table, prefix in (("12", first, "S"), ("18", second, "S18")):
            for arm in ("joint", "independent"):
                name = next(v for v in names[label] if v.startswith(f"{prefix}/{arm}"))
                value[label, arm] = np.array([_identity(list(table.values()), lambda r: r["variants"][name][k])
                                              for k in ("heldout_cmr_mm", "heldout_tee_mm")])
        total = lambda v, t: np.median(v[0][t]) + np.median(v[1][t])
        everyone = np.arange(30)
        statistics = {
            "joint": lambda t: total(value["18", "joint"], t) - total(value["12", "joint"], t),
            "independent": lambda t: total(value["18", "independent"], t) - total(value["12", "independent"], t)}
        statistics["joint_fitting_cost"] = lambda t: statistics["joint"](t) - statistics["independent"](t)
        for name, statistic in statistics.items():
            rng = np.random.default_rng(SEED)
            draws = [statistic(rng.integers(0, 30, size=30)) for _ in range(RESAMPLES)]
            report[key][name] = {"observed": float(statistic(everyone)), "lower": float(np.percentile(draws, 2.5)),
                                 "upper": float(np.percentile(draws, 97.5))}
        for arm in ("joint", "independent"):
            report[key][arm]["identities_lower"] = int(
                (value["18", arm].sum(axis=0) < value["12", arm].sum(axis=0)).sum())
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "E130_modes.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"anatomy": cmd_anatomy, "distances": cmd_distances, "modes": cmd_modes}[sys.argv[1]](*sys.argv[2:])
