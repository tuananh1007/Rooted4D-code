"""Late fusion's and Rooted4D's attachment gap at each level of the intervention study (E92).

Descriptive: the gap was not among the endpoints of that study's protocol. Reads the
per-sample test rows of the 96-node realistic-session benchmark's interventions, which are
kept on the cluster, and writes E92_late_fusion_gap.json (medians and quartiles over the
60 test samples of each level).

    python late_fusion_gap.py <results root>/e100/v4n96o/e92 > E92_late_fusion_gap.json
"""

import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1]
out = {"source": "per-sample test rows of the intervention study (E92) on the 96-node realistic-session "
                 "benchmark, results/e100/v4n96o/e92/<digest>/shard_*.jsonl on Delta",
       "statistic": "median over 60 test samples of attachment_residual_mm",
       "note": "descriptive; this column was not part of the pre-specified analysis; computed 2026-12-23",
       "levels": {}}
for directory in sorted(glob.glob(os.path.join(root, "*"))):
    if not os.path.isdir(directory):
        continue
    spec = None
    for path in glob.glob(os.path.join(directory, "*.json")):
        try:
            spec = json.load(open(path))
            break
        except Exception:
            pass
    rows = [json.loads(line) for path in glob.glob(os.path.join(directory, "**", "shard_*.jsonl"), recursive=True)
            for line in open(path) if line.strip()]
    entry = {}
    for name in ("S/late_fusion_trajectory", "S/joint"):
        gap = np.array([row["variants"][name]["attachment_residual_mm"] for row in rows], float)
        entry[name] = {"median": float(np.median(gap)), "p25": float(np.percentile(gap, 25)),
                       "p75": float(np.percentile(gap, 75)), "max": float(gap.max()), "samples": int(gap.size)}
    out["levels"][os.path.basename(spec["benchmark"])] = dict(entry, rows=os.path.basename(directory))
print(json.dumps(out, indent=1))
