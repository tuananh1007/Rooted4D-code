"""Annulus distance from its best plane (RMS, mm) in the test samples' true CMR and TEE geometry over 16 phases."""
import glob, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from rooted4d.motion import FourierMotion
from rooted4d.synthetic.benchmark import session_residual
D = "/work/hdd/bhio/avu2/Rooted4D/data/derived"
P = np.linspace(0, 1, 16, endpoint=False)
def off(r):
    c = r - r.mean(0); return float(np.sqrt(((c @ np.linalg.svd(c, full_matrices=False)[2][2]) ** 2).mean()))
def one(f):
    b = np.load(f, allow_pickle=True); x = b["template_vertices"]; n = (len(x) - 1) // 3
    g = FourierMotion(base=x, coefficients=b["motion_coefficients"]).evaluate(P)[:, :n]
    s = session_residual(P, b["session_static"], b["session_dynamic"])[:, :n]
    return off(x[:n]), [off(r) for r in g - 0.5 * s], [off(r) for r in g + 0.5 * s]
if __name__ == "__main__":
    q = lambda v: [round(float(x), 3) for x in np.percentile(np.ravel(v), (5, 50, 95, 100))]
    for name in ("e100-v4n96o", "e100-v3n96o"):
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(one, sorted(glob.glob(f"{D}/{name}/samples/test/*.npz"))))
        print(name, len(R), "reference max", max(r[0] for r in R), "| CMR p5/50/95/max", q([r[1] for r in R]), "| TEE", q([r[2] for r in R]))
