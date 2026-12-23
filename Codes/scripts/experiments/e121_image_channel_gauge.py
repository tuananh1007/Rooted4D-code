"""E121: the six-sample image-channel study (E27) with and without the session-gauge correction.

E27 asked which image channel makes image-domain fits worse than point fits, on the first six
small-session test samples at 24 ring nodes and 12 modes, with the NumPy Levenberg-Marquardt
solver. Its driver was not kept in the repository; the protocol here is taken from it. E27 ran
before E120's correction: the session prior and the point residuals used the session blocks after
the cross-session gauge, while the image residuals used the raw blocks. This script refits the
study both ways on one machine, so the two differ in that line alone.

    python e121_image_channel_gauge.py run <rows dir> [workers]        every fit, one JSON file each
    python e121_image_channel_gauge.py analyze <rows dir> [older rows]  -> results/benchmark/E121/

``raw`` restores the residual as it was before E120, ``gauged`` is the current code. Point fits do
not use the image residuals and are fitted once.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

ROOT = Path("data/derived/semisynthetic-real-v3")
STORED = Path("results/benchmark/E27_image_channel.json")
OUTPUT = Path("results/benchmark/E121")
N_MODES, N_SAMPLES = 12, 6
BASE = dict(fourier_order=2, session_order=1, motion_prior_weight=1.0, max_iterations=12)
ARMS = ("point_only", "cmr_image_tee_point", "cmr_point_tee_image", "both_image")
KEYS = ("rotation_deg", "translation_mm", "phase_map_cycles")


def _config(arm: str):
    from rooted4d.inference.image_evidence import noise_weights
    from rooted4d.inference.joint import SolverConfig

    cmr, tee = noise_weights(0.015, 0.12)
    return SolverConfig(**BASE, **{
        "point_only": {},
        "cmr_image_tee_point": dict(use_cmr=False, use_tee=True, cmr_image_weight=cmr, tee_image_weight=0.0),
        "cmr_point_tee_image": dict(use_cmr=True, use_tee=False, cmr_image_weight=0.0, tee_image_weight=tee),
        "both_image": dict(use_cmr=False, use_tee=False, cmr_image_weight=cmr, tee_image_weight=tee),
    }[arm])


def fit_one(task: tuple[int, str, str, str]) -> str:
    index, arm, gauge, out = task
    target = Path(out) / f"{index}_{arm}_{gauge}.json"
    if target.exists():
        return f"{target.name} kept"

    from rooted4d.experiments.benchmark_eval import benchmark_problem, fit_benchmark_model, sample_paths
    from rooted4d.inference import image_evidence, joint
    from rooted4d.inference.joint import fit_joint_scene
    from rooted4d.inference.problem import pose_errors
    from rooted4d.motion import circular_distance

    # Set for every fit, never left over: a pooled worker runs many fits, and one that had run a raw
    # fit would otherwise run its later gauged fits raw as well.
    if gauge == "raw":  # the image residuals before E120: geometry from the ungauged session blocks
        image_evidence._apply_gauges = lambda parameters, model, config: parameters
    else:
        image_evidence._apply_gauges = joint._apply_gauges

    model, _ = fit_benchmark_model(ROOT, n_modes=N_MODES, n_motion=4, n_session=2)
    path = sample_paths(ROOT, "test")[index]
    evidence = image_evidence.evidence_from_sample(path, model, budget=200, n_cmr_frames=4, n_tee_frames=4)
    with np.load(path, allow_pickle=True) as blob:
        true_phases = np.asarray(blob["tee_true_phases"], dtype=float)
        frames = np.searchsorted(np.asarray(blob["tee_times"], dtype=float), evidence.tee_times)
    config = _config(arm)
    problem = benchmark_problem(path, model, config)
    started = time.time()
    fit = fit_joint_scene(problem.observations, model, config, phase_offset_candidates=6,
                          image=None if arm == "point_only" else evidence)
    seconds = time.time() - started
    errors = pose_errors(fit.parameters, problem.truth)
    mapped = np.asarray(fit.parameters.warp().evaluate(evidence.tee_times), dtype=float)
    row = {"arm": arm, "gauge": gauge, "sample": path.stem,
           "rotation_deg": float(errors["rotation_deg"]), "translation_mm": float(errors["translation_mm"]),
           "phase_map_cycles": float(np.median(circular_distance(mapped, true_phases[frames]))),
           "seconds": round(seconds, 1), "process": os.getpid()}
    partial = target.with_suffix(".tmp")
    partial.write_text(json.dumps(row))
    partial.rename(target)
    return f"{target.name} {seconds:.0f}s"


def cmd_run(out: str, workers: str = "0") -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    tasks = [(i, arm, gauge, out) for arm in reversed(ARMS) for i in range(N_SAMPLES)
             for gauge in (("raw",) if arm == "point_only" else ("raw", "gauged"))
             if gauge in os.environ.get("R4D_GAUGES", "raw,gauged").split(",")]
    with ProcessPoolExecutor(int(workers) or os.cpu_count()) as pool:
        for done in pool.map(fit_one, tasks):
            print(done, flush=True)
    (Path(out) / "run.json").write_text(json.dumps(
        {"benchmark": str(ROOT), "n_modes": N_MODES, "n_samples": N_SAMPLES, "solver": BASE,
         "numpy": np.__version__, "processor": platform.machine(), "commit": os.environ.get("R4D_COMMIT", "")}, indent=1))


def _load(directory: str) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted(Path(directory).glob("[0-9]_*.json"))]
    return {(r["arm"], r["gauge"], r["sample"]): r for r in rows}


def cmd_analyze(directory: str, older: str = "") -> None:
    rows = _load(directory)
    stored = {(r["arm"], r["sample"]): r for r in json.loads(STORED.read_text())["rows"]}
    samples = sorted({k[2] for k in rows})
    assert len(samples) == N_SAMPLES and len(rows) == 7 * N_SAMPLES, (len(samples), len(rows))

    def values(arm, gauge, key):
        return np.array([rows[arm, "raw" if arm == "point_only" else gauge, s][key] for s in samples])

    report = {"experiment": "E121_image_channel_gauge", "reruns": str(STORED), "benchmark": str(ROOT),
              "split": "test", "n_modes": N_MODES, "n_samples": N_SAMPLES,
              "run": json.loads((Path(directory) / "run.json").read_text())}
    report["point_fits_max_abs_difference_from_stored"] = {
        key: float(max(abs(rows["point_only", "raw", s][key] - stored["point_only", s][key]) for s in samples)) for key in KEYS}
    report["medians"] = {"stored": {a: {k: float(np.median([stored[a, s][k] for s in samples])) for k in KEYS} for a in ARMS}}
    for gauge in ("raw", "gauged"):
        report["medians"][gauge] = {a: {k: float(np.median(values(a, gauge, k))) for k in KEYS} for a in ARMS}
        report.setdefault("paired_vs_point", {})[gauge] = table = {}
        for arm in ARMS[1:]:
            table[arm] = {}
            for key in KEYS:
                diff = values(arm, gauge, key) - values("point_only", gauge, key)
                signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * N_SAMPLES)).reshape(N_SAMPLES, -1).T
                null = np.abs((signs * diff).mean(axis=1))
                table[arm][key] = {"median_minus_point": float(np.median(diff)), "positive": int((diff > 0).sum()),
                                   "p_exact_sign_flip": float((null >= abs(diff.mean()) * (1 - 1e-12)).mean())}
    report["seconds_median"] = {a: float(np.median([r["seconds"] for (arm, _, _), r in rows.items() if arm == a])) for a in ARMS}
    if older:
        before = _load(older)
        def largest(first, second):  # per arm: the largest per-sample difference between two sets of fits
            return {arm: {key: float(max(abs(first(arm, s)[key] - second(arm, s)[key]) for s in samples)) for key in KEYS}
                    for arm in ARMS}

        def september(arm, sample):
            return before[arm, "raw", sample]

        report["max_abs_difference"] = {
            "september_code_here_vs_stored": largest(september, lambda arm, s: stored[arm, s]),
            "current_raw_vs_september_code": largest(lambda arm, s: rows[arm, "raw", s], september)}
        report["medians"]["september_code"] = {
            a: {k: float(np.median([september(a, s)[k] for s in samples])) for k in KEYS} for a in ARMS}
        report["september_rows"] = [before[k] for k in sorted(before)]
    report["rows"] = [rows[k] for k in sorted(rows)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "E121_image_channel_gauge.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("rows")}, indent=1))


if __name__ == "__main__":
    {"run": cmd_run, "analyze": cmd_analyze}[sys.argv[1]](*sys.argv[2:])
