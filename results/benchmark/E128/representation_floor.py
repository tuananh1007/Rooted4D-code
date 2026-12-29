"""What each shape space can represent on planar and nonplanar composites (descriptive, after E128's test was read).

Every held-out identity's template is projected onto the span of each shape space learned from the training
identities, by least squares in physical coordinates. The error is what no fit in that space can remove; it needs no
image evidence, prior, session or phase. Three allocations of the structured space's 48 columns are listed because
they are the ones the development protocol compared; none is selected here.
"planar" is E108's clocked composite, rebuilt from the same donors by the generator's own ``combine_donors``;
"nonplanar" is E128's stored template. The control rebuilds the stored templates with E128's wrapper.

    PYTHONPATH=Codes python results/benchmark/E128/representation_floor.py <out.json>
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("e128", "Codes/scripts/experiments/e128_nonplanar_annulus.py")
e128 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e128)
from rooted4d.experiments import benchmark_eval, structured_model  # noqa: E402
from rooted4d.geometry import make_toy_complex  # noqa: E402
from rooted4d.synthetic.donors import combine_donors, load_donor_manifest  # noqa: E402

KEY = "v4n96p"  # both benchmarks share the composites
SPACES = {"global 48": None, "structured 12+3x12": (12, 12), "structured 18+3x10": (18, 10),
          "structured 24+3x8": (24, 8)}


def templates(donors, wrapped):
    e108 = e128._load("e108_clocked_composites")
    combine = e128.nonplanar(combine_donors) if wrapped else combine_donors
    out = {}
    for split in ("train", "val", "test"):
        pairs = {}
        for r in e108._manifest(e128.benchmark(KEY), split):
            pairs.setdefault((r["whole_heart_donor_id"], r["valve_donor_id"]), r["relative_path"])
        out[split] = np.stack([combine(donors[h], donors[v], 96, orient_valve=True) for h, v in sorted(pairs)])
        if wrapped:
            stored = np.stack([np.load(Path(e128.benchmark(KEY)) / pairs[p])["template_vertices"] for p in sorted(pairs)])
            worst = float(np.abs(stored - out[split]).max())
            print("control: stored against rebuilt templates,", split, worst, flush=True)
            assert worst < 1e-6
    return out


def spans(train):
    mean = train.mean(axis=0)
    deviations = train - mean
    structure = structured_model._Structure(mean, benchmark_eval.benchmark_topology(e128.benchmark(KEY)))
    ring, residuals = structure.split(deviations)
    for name, dims in SPACES.items():
        if dims is None:
            yield name, mean, structured_model._principal_basis(deviations.reshape(len(train), -1), 48)
        else:
            columns = structure.span(structured_model._principal_basis(ring, dims[0]),
                                     {k: structured_model._principal_basis(v, dims[1]) for k, v in residuals.items()})
            left, singular, _ = np.linalg.svd(columns, full_matrices=False)
            yield name, mean, left[:, singular > structured_model.RANK_TOLERANCE * singular[0]]


def main(out):
    pool = load_donor_manifest(Path("data/derived/donors_v3_n96a/donors.json"), 96)
    donors = {d.donor_id: d for group in pool for d in group}
    groups = make_toy_complex(n_annulus=96).groups
    regions = {"ring": groups["annulus"], "cmr": groups["cmr_visible"], "tee": groups["tee_visible"]}
    report = {"what": " ".join(__doc__.split("\n\n")[1].split()), "key": KEY, "composites": {}}
    for label, wrapped in (("planar", False), ("nonplanar", True)):
        shapes = templates(donors, wrapped)
        entry = report["composites"][label] = {}
        for name, mean, basis in spans(shapes["train"]):
            entry[name] = {"rank": basis.shape[1]}
            for split in ("val", "test"):
                flat = (shapes[split] - mean).reshape(len(shapes[split]), -1)
                residual = (flat - flat @ basis @ basis.T).reshape(shapes[split].shape)
                rms = {k: np.sqrt((residual[:, v] ** 2).sum(-1).mean(-1)) for k, v in regions.items()}
                entry[name][split] = {k: float(np.median(v)) for k, v in rms.items()}
                entry[name][split]["identities"] = len(flat)
            print(label, name, entry[name]["rank"], {s: {k: round(v, 3) for k, v in entry[name][s].items()}
                                                     for s in ("val", "test")}, flush=True)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
