"""How far apart Rooted4D's two session geometries are on the annulus (descriptive, 28 December 2026).

Rooted4D assembles one attached geometry per session, so its attachment gap (zero) is measured inside one
session's geometry. The two geometries still differ by the estimated session change, and the per-modality
residual field adds a second difference. This script measures that difference on the test samples as late
fusion's gap is measured: the largest absolute coordinate difference between the two rings, in the CMR frame,
over the same 32 phases. It also evaluates the true difference (the simulated session change).

It re-runs E116's stored test specifications through the unchanged driver, records the fitted parameters and
fields on the way, and compares every score with the stored rows. No setting is selected here.

    PYTHONPATH=Codes R4D_WORKERS=30 python results/benchmark/E116/session_ring_difference.py <out.json>
"""

import importlib.util
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np

import rooted4d.inference.residual_field as rf
from rooted4d.experiments.benchmark_eval import sample_paths
from rooted4d.synthetic.benchmark import session_residual

HERE = Path(__file__).resolve().parent
KEYS = ("v4n96o", "v3n96o")
_spec = importlib.util.spec_from_file_location("e59", "Codes/scripts/experiments/e59_unknown_alignment.py")
e59 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e59)
CAPTURE = {}


def _wrap(name, original):
    def call(*args, **kwargs):
        out = original(*args, **kwargs)
        CAPTURE.setdefault(name, []).append((args, out))
        return out
    return call


rf.fit_joint_scene = _wrap("fit", rf.fit_joint_scene)
rf.solve_field = _wrap("field", rf.solve_field)


def _largest(difference):
    """Largest absolute coordinate, and RMS over vertices and phases of the displacement."""
    return {"max_abs_mm": float(np.abs(difference).max()),
            "rms_mm": float(np.sqrt(np.mean((difference ** 2).sum(-1))))}


def one(path):
    CAPTURE.clear()
    row = e59.run_sample(path)
    (args, fit), = CAPTURE["fit"]
    model, config = args[1], args[2]
    shared, cmr_field, tee_field = [out for _, out in CAPTURE["field"]]   # the spec's order: shared, then per session
    phases, order = rf.GAP_PHASES, config.fourier_order
    ring = np.sort(model.groups["annulus"])
    rows = model.observation_rows(ring)
    geometry = {m: model.physical_coordinates(rf.latent_trajectory(fit.parameters, phases, m, model, config))[:, rows]
                for m in ("cmr", "tee")}
    fitted = geometry["tee"] - geometry["cmr"]
    extra = (rf.evaluate_field(tee_field, phases, order) - rf.evaluate_field(cmr_field, phases, order))[:, rows]
    with np.load(path, allow_pickle=True) as blob:
        truth = session_residual(phases, blob["session_static"], blob["session_dynamic"])[:, ring]
    outcome = next(iter(row["variants"].values()))
    return {"sample": row["sample"], "identity": row["identity"], "scores": outcome["extras"]["by_config"],
            "rotation_deg": outcome["rotation_deg"], "field_configs": [c for c in outcome["extras"]["by_config"]],
            "ring_between_sessions": {"joint_fit_and_shared_field": _largest(fitted),
                                      "per_modality_field": _largest(fitted + extra), "truth": _largest(truth),
                                      "joint_fit_error": _largest(fitted - truth),
                                      "per_modality_field_error": _largest(fitted + extra - truth)}}


def main(out):
    report = {"what": __doc__.split("\n\n")[1].replace("\n", " "), "sets": {}}
    for key in KEYS:
        stored_dir = HERE / "rows" / f"{key}_test"
        spec = json.loads((stored_dir / "spec.json").read_text())
        stored = {r["sample"]: next(iter(r["variants"].values()))
                  for r in map(json.loads, (stored_dir / "shard_000_of_001.jsonl").read_text().splitlines())}
        paths = [str(p) for p in sample_paths(Path(spec["benchmark"]), spec["split"])]
        with multiprocessing.get_context("fork").Pool(int(os.environ.get("R4D_WORKERS", 4)), e59._initialise,
                                                      (spec,)) as pool:
            rows = sorted(pool.imap_unordered(one, paths), key=lambda r: r["sample"])
        assert len(rows) == len(stored) == 60
        drift = max(abs(r["scores"][c][k] - stored[r["sample"]]["extras"]["by_config"][c][k])
                    for r in rows for c in r["scores"] for k in ("heldout_cmr_mm", "heldout_tee_mm"))
        kinds = list(rows[0]["ring_between_sessions"])
        report["sets"][key] = {
            "n_samples": len(rows), "n_identities": len({r["identity"] for r in rows}),
            "largest_score_difference_from_stored_rows_mm": drift,
            "largest_gap_within_one_session_mm": max(r["scores"][c]["attachment_residual_mm"] for r in rows
                                                     for c in r["scores"]),
            "sample_medians": {kind: {m: float(np.median([r["ring_between_sessions"][kind][m] for r in rows]))
                                      for m in ("max_abs_mm", "rms_mm")} for kind in kinds},
            "rows": [{k: r[k] for k in ("sample", "identity", "ring_between_sessions")} for r in rows]}
        print(key, json.dumps({k: v for k, v in report["sets"][key].items() if k != "rows"}, indent=1), flush=True)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
