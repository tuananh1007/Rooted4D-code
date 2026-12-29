"""How much each shape basis can vary once the ring is fixed (descriptive, 28 December 2026).

For the global and the structured basis of each 96-node benchmark, the singular values of the basis restricted to
the ring vertices, with the columns scaled to one training standard deviation. A direction of shape weights whose
restricted singular value is small barely moves the ring: it is interior variation left after the ring is fixed.
Counts are given for exact zero and for tolerances in mm RMS over the ring.

    PYTHONPATH=Codes python results/benchmark/E127/boundary_conditioning.py <out.json>
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("e59", "Codes/scripts/experiments/e59_unknown_alignment.py")
e59 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e59)
TOLERANCES = (1e-9, 0.05, 0.1, 0.25, 0.5)


def main(out):
    report = {"what": " ".join(__doc__.split("\n\n")[1].split()), "benchmarks": {}}
    for key in ("v4n96o", "v3n96o"):
        spec = json.loads(Path(f"results/benchmark/E116/rows/{key}_test/spec.json").read_text())
        entry = {}
        for name, recipe in spec["models"].items():
            model = e59.build_model(Path(spec["benchmark"]), recipe)[0]
            basis, deviation = np.asarray(model.shape_basis), np.asarray(model.shape_scales)
            basis = basis.reshape(-1, 3, basis.shape[-1]) if basis.ndim == 2 else basis
            ring = model.observation_rows(np.sort(model.groups["annulus"]))
            scaled = basis * deviation
            values = np.linalg.svd(scaled[ring].reshape(-1, scaled.shape[-1]) / np.sqrt(len(ring)), compute_uv=False)
            values = np.concatenate([values, np.zeros(scaled.shape[-1] - len(values))])
            entry[name] = {"ring_singular_values_mm": values.tolist(), "interior_directions_at_tolerance_mm": {
                f"{t:g}": int((values <= t).sum()) for t in TOLERANCES}}
            print(key, name, entry[name]["interior_directions_at_tolerance_mm"], np.round(values[[0, 11, 12, 23, 47]], 4))
        report["benchmarks"][key] = entry
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
