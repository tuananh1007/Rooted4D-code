"""Planarity of the benchmark annuli: template, over the cycle with session change, shape space, valve donors."""
import glob, json, sys, numpy as np
D = "/work/hdd/bhio/avu2/Rooted4D/data/derived"
q = lambda v: [round(float(x), 3) for x in np.percentile(v, (5, 50, 95))]
def off(r):
    c = r - r.mean(0); n = np.linalg.svd(c, full_matrices=False)[2][2]; return float(np.sqrt(((c @ n) ** 2).mean())), n
for name in ("e100-v4n96o", "e100-v3n96o"):
    rings = {}
    for split in ("train", "test"):
        T = []; base = []; common = []; cyc = []
        for f in sorted(glob.glob(f"{D}/{name}/samples/{split}/*.npz")):
            b = np.load(f, allow_pickle=True); x = b["template_vertices"]; n = (len(x) - 1) // 3
            T.append(x[:n]); base.append(off(x[:n])[0])
            H = b["motion_coefficients"]; K = len(H) // 2
            for t in np.linspace(0, 1, 16, endpoint=False):
                g = x[:n] + sum(H[2*k][:n] * np.cos(2*np.pi*(k+1)*t) + H[2*k+1][:n] * np.sin(2*np.pi*(k+1)*t) for k in range(K))
                common.append(off(g)[0])
                s = b["session_static"][:n] + b["session_dynamic"][:n] * np.cos(2*np.pi*t)
                cyc.append(off(g + 0.5 * s)[0])
        rings[split] = np.stack(T)
        print(name, split, len(T), "template max", max(base), "| motion", q(common), "| motion+half session (cos phase only)", q(cyc), flush=True)
    R = rings["train"]; N = np.stack([off(r)[1] for r in R]); N *= np.sign(N @ N[0])[:, None]
    print("  training ring normals: max angle from the first (deg)", round(float(np.degrees(np.arccos(np.clip(N @ N[0], -1, 1))).max()), 6))
    m = R.mean(0); d = (R - m).reshape(len(R), -1); u = np.linalg.svd(d, full_matrices=False)[2][:12].reshape(12, -1, 3)
    print("  mean ring off plane", off(m)[0], "; mean + 20 mm-RMS of each of 12 ring modes, max off plane", max(off(m + v * 20 * np.sqrt(len(m)))[0] for v in u))
p = json.load(open(f"{D}/donors_v3_n96/donors.json"))["donors"]
for tag in ("heart", "valve"):
    v = [off(np.load(f"{D}/donors_v3_n96/{x['path']}")[k][:96])[0] for x in p if f"/{tag}-" in x["path"] for k in [next(k for k in ("vertices", "template_vertices") if k in np.load(f"{D}/donors_v3_n96/{x['path']}").files)]]
    print(tag, "donors", len(v), "off plane", q(v), "max", max(v))
