"""MITEA's missing-frame task against direct displacement transfer (descriptive, 28 December 2026, post hoc).

No shape model and no fit: the visible end-systolic chambers of the two modalities are aligned by a rigid Kabsch
fit over the corresponding vertices, and the other modality's end-systolic to end-diastolic displacement is rotated
and added to the visible chamber. A second version places the other modality's end-diastolic chamber itself. Both
are told which frames are end-systolic and end-diastolic, which Rooted4D and late fusion have to estimate through
the phase offset, so they are oracle-phase diagnostics. A third version is not told: it takes the other modality's
frame that fits the visible chamber better after the rigid alignment as the matching one. The error is the mean point error at the hidden frame, as in
the study. Rooted4D and late fusion are fitted again by the study's own code, as a check.

    PYTHONPATH=Codes R4D_WORKERS=30 R4D_ALLOW_TEST=1 python results/benchmark/E117/displacement_transfer.py <out.json>
"""

import importlib.util
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("e117m", "Codes/scripts/experiments/e117_mitea_field.py")
m = importlib.util.module_from_spec(_spec)
sys.modules["e117m"] = m
_spec.loader.exec_module(m)
CONVENTION = "es_only"


def kabsch(source, target):
    a, b = source - source.mean(0), target - target.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rotation, target.mean(0) - source.mean(0) @ rotation.T


def main(out):
    report = {"what": " ".join(__doc__.split("\n\n")[1].split()), "splits": {}}
    for split in ("val", "test"):
        m._prepare(CONVENTION, split, False)
        chambers = m.CONTEXT[CONVENTION][4]
        subjects = sorted({k[0] for k in chambers})
        with multiprocessing.get_context("fork").Pool(int(os.environ.get("R4D_WORKERS", 4))) as pool:
            rows = pool.map(m._task, [(CONVENTION, s, h, [["shared", 0.0, 0.0, 10.0]])
                                      for s in subjects for h in m.VARIANTS], chunksize=1)
        entry = {"subjects": len(subjects)}
        for held_out in m.VARIANTS:
            hidden, other = ("prediction", "label") if held_out == "echo_ED" else ("label", "prediction")
            arms = {"rooted4d": m._values(rows, CONVENTION, held_out, "joint_fit"),
                    "frame_transfer": m._values(rows, CONVENTION, held_out, "transfer"),
                    "displacement_transfer": {}, "displacement_transfer_own_phase": {}, "rigid_placement": {},
                    "no_motion": {}}
            matched = 0
            for s in subjects:
                es, ed = (chambers[(s, "scan1", p, hidden)] for p in ("ES", "ED"))
                oes, oed = (chambers[(s, "scan1", p, other)] for p in ("ES", "ED"))
                rotation, translation = kabsch(oes, es)
                # Without phase labels: the other modality's frame with the smaller rigid residual is the match.
                fits = [(np.sqrt(((a @ q[0].T + q[1] - es) ** 2).sum(1).mean()), q[0], a, b)
                        for a, b in ((oes, oed), (oed, oes)) for q in (kabsch(a, es),)]
                _, own_rotation, match, rest = min(fits, key=lambda f: f[0])
                matched += match is oes
                for name, guess in (("displacement_transfer_own_phase", es + (rest - match) @ own_rotation.T),
                                    ("displacement_transfer", es + (oed - oes) @ rotation.T),
                                    ("rigid_placement", oed @ rotation.T + translation), ("no_motion", es)):
                    arms[name][s] = float(np.linalg.norm(guess - ed, axis=1).mean())
            entry[held_out] = {"matching_frame_found": matched, "medians_mm": {a: float(np.median(list(v.values()))) for a, v in arms.items()},
                               "rooted4d_minus": {a: m.E99._paired(arms["rooted4d"], v) for a, v in arms.items()
                                                  if a != "rooted4d"}}
            print(split, held_out, matched, {a: round(v, 2) for a, v in entry[held_out]["medians_mm"].items()},
                  {a: [round(v[k], 2) for k in ("observed", "lower", "upper")]
                   for a, v in entry[held_out]["rooted4d_minus"].items()}, flush=True)
        report["splits"][split] = entry
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
