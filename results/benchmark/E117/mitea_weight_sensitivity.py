"""MITEA's missing-frame task at the 96-node main configuration's prior weights (descriptive, 28 December 2026).

The study keeps the weights that validation had selected on the development construction's 24-node benchmark
(joint fit 2 and 1/64; late fusion 1/64 for CMR and 8 for echo). This script repeats the end-systolic study with
the weights of the 96-node main configuration for both methods. Everything else is E117's: model, perturbations,
start and transfer. The kept weights are fitted again as a check. Nothing is selected, and the comparison was
decided on after the test results were known.

    PYTHONPATH=Codes R4D_WORKERS=30 R4D_ALLOW_TEST=1 R4D_RESULTS=<results root> \\
        python results/benchmark/E117/mitea_weight_sensitivity.py <out.json>
"""

import importlib.util
import json
import multiprocessing
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("e117m", "Codes/scripts/experiments/e117_mitea_field.py")
m = importlib.util.module_from_spec(_spec)
sys.modules["e117m"] = m            # so that the pool can pickle its task function
_spec.loader.exec_module(m)
CONVENTION = "es_only"
STORED = json.loads(Path("results/benchmark/E117/E117_mitea_test.json").read_text())["minus"][CONVENTION]


def main(out):
    frozen, _ = m.E116._frozen("v4n96o")
    variants = {v["name"]: v for v in frozen["variants"]}
    joint = variants[m.E116.ROOTED]["overrides"]
    late = variants[m.E116.LATE].get("options") or {}
    report = {"what": __doc__.split("\n\n")[1].replace("\n", " "), "main_configuration_weights": {
        "joint": joint, "late_fusion": late.get("modality_overrides")}, "splits": {}}
    for split in ("val", "test"):
        m._prepare(CONVENTION, split, False)
        model, base, kept_joint, kept_late, chambers, record = m.CONTEXT[CONVENTION]
        report.setdefault("kept_weights", {"joint": [kept_joint.identity_prior_weight, kept_joint.session_prior_weight],
                                           "late_fusion": kept_late.get("modality_overrides")})
        m.CONTEXT["main"] = (model, base, replace(base, **joint),
                             dict(kept_late, modality_overrides=late["modality_overrides"]), chambers, record)
        subjects = sorted({k[0] for k in chambers})
        tasks = [(c, s, h, [["shared", 0.0, 0.0, 10.0]]) for c in (CONVENTION, "main") for s in subjects
                 for h in m.VARIANTS]
        with multiprocessing.get_context("fork").Pool(int(os.environ.get("R4D_WORKERS", 4))) as pool:
            rows = pool.map(m._task, tasks, chunksize=1)
        entry = {"subjects": len(subjects)}
        for name, convention in (("kept", CONVENTION), ("main_configuration", "main")):
            for held_out in m.VARIANTS:
                ours, transfer = (m._values(rows, convention, held_out, arm) for arm in ("joint_fit", "transfer"))
                entry[f"{name}/{held_out}"] = {
                    "n": [len(ours), len(transfer)], "rooted4d_median_mm": float(np.median(list(ours.values()))),
                    "transfer_median_mm": float(np.median(list(transfer.values()))),
                    "rooted4d_minus_transfer": m.E99._paired(ours, transfer)}
        report["splits"][split] = entry
        print(split, json.dumps(entry, indent=1, default=float), flush=True)
    for held_out in m.VARIANTS:
        now = report["splits"]["test"][f"kept/{held_out}"]["rooted4d_minus_transfer"]["observed"]
        then = STORED["joint fit - late fusion, frame transfer"][held_out]["observed"]
        report.setdefault("kept_weights_drift_from_stored_mm", {})[held_out] = abs(now - then)
    print(report["kept_weights_drift_from_stored_mm"], report["main_configuration_weights"], report["kept_weights"])
    Path(out).write_text(json.dumps(report, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
