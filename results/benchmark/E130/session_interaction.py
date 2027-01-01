"""E130, exploratory: does Rooted4D's gain over late fusion differ with and without session change?

Difference of the paired differences of medians (realistic session minus session scale 0), and, for the shape
spaces, nonplanar minus clocked planar composites. 20,000 identity resamples, seed 20260910, unadjusted. Written
on 31 December 2026 after an external review. Run from the repository root; reads stored records only.
"""
import collections, glob, json
import numpy as np

B, R, L = "results/benchmark/", "S/joint", "S/late_fusion_trajectory"


def means(records, value):
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["identity"]].append(value(r))
    return {k: np.mean(v) for k, v in groups.items()}


def interval(columns, statistic):
    keys = sorted(columns[0])
    assert all(sorted(c) == keys for c in columns)
    x = [np.array([c[k] for k in keys]) for c in columns]
    n, rng = len(keys), np.random.default_rng(20260910)
    draws = [statistic([c[i] for c in x]) for i in (rng.integers(0, n, n) for _ in range(20000))]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"observed": float(statistic(x)), "lower": float(low), "upper": float(high), "identities": n}


def rows(path):
    return [json.loads(line) for f in sorted(glob.glob(B + path + "/*.jsonl")) for line in open(f)]


out, m = {"session_change": {}, "nonplanar_minus_clocked": {}}, np.median
for name, file, key in (("whole_anatomy", "anatomy", "all"), ("leaflet_1", "distances", "anterior"),
                        ("leaflet_2", "distances", "posterior")):
    records = json.load(open(f"{B}E130/E130_{file}.json"))["records"]
    for target in ("session_free", "cmr_session"):
        columns = [means(records[b], lambda r: r["methods"][a][target][key])
                   for b in ("v4n96o", "v4n96o, session scale 0") for a in (R, L)]
        out["session_change"][f"{name}, {target}"] = interval(
            columns, lambda x: (m(x[0]) - m(x[1])) - (m(x[2]) - m(x[3])))
for v in ("v4", "v3"):
    columns = [means(rows(p), lambda r: r["variants"][a][k])
               for p in (f"E128/rows/{v}n96p_test", f"E108/rows/{v}n96a_test")
               for a in (R, "G/joint") for k in ("heldout_cmr_mm", "heldout_tee_mm")]
    out["nonplanar_minus_clocked"][v] = interval(
        columns, lambda x: (m(x[0]) + m(x[1]) - m(x[2]) - m(x[3])) - (m(x[4]) + m(x[5]) - m(x[6]) - m(x[7])))
json.dump(out, open(B + "E130/session_interaction.json", "w"), indent=1)
for group in out.values():
    for k, v in group.items():
        print(k, [round(x, 3) for x in v.values()])
