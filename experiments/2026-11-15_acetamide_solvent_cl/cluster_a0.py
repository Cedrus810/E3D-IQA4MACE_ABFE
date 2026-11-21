"""acetamide solvent leg, design §7.3.1 (MM clustering + thermodynamics): a_0^cl = -RT ln sum_c p_c exp(-b <dU>_c).
MM frames: head_calibration step 2, prep 1-10 (298.15 K, 2 ns each), the 2000 frames already scored (every 10 ps;
dU = bb_minus_MM = C_bb - C_MM, K2). Clustering: k-means on standardized MM-computable descriptors (cluster_test.py of
2026-11-13_next_route: ligand bond lengths, O/N coordination, H-bond counts, MM point-charge field, C_MM).
Reports a_0^cl over k (10 seeds), prep-level bootstrap (preps are the independent MM runs; re-standardize and
re-cluster each replicate), the per-frame reweighting value and <dU>_MM for reference, and the leg
dF_dec^K2 = sum dF^V - a_0^cl with sum dF^V = +34.13 +- 0.49 kJ/mol (2026-10-26_mm_bridge, PBS 27020). 0 model calls."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ruigengji/E3D/experiments/2026-11-13_next_route")
import cluster_test as ct  # noqa: E402  (loads the 2000 frames and descriptors)

RT, D, du = ct.RT, ct.D, ct.du
prep = np.repeat(np.arange(1, 11), 200)
assert len(du) == 2000
DFV, DFV_SD = 34.13, 0.49


def a_cl(Dm, y, k, seed):
    X = (Dm - Dm.mean(0)) / Dm.std(0)
    lab, _ = ct.kmeans(X, k, np.random.default_rng(seed))
    ids = [j for j in range(k) if (lab == j).any()]
    return ct.a0(np.array([y[lab == j].mean() for j in ids]), [(lab == j).sum() for j in ids])


out = {"a0_frame_reweighting": ct.a0(du), "mean_dU_MM": float(du.mean()), "k_scan": {}, "bootstrap": {}}
print(f"<dU>_MM {du.mean():.2f}; per-frame reweighting {ct.a0(du):.2f} kJ/mol")
for k in (2, 5, 10, 20, 50):
    v = [a_cl(D, du, k, s) for s in range(10)]
    out["k_scan"][k] = v
    print(f"k={k:3d}: a0_cl over 10 seeds: mean {np.mean(v):.2f}, range {min(v):.2f} .. {max(v):.2f}")
rng = np.random.default_rng(2026)
for k in (5, 10, 20):
    bs = []
    for _ in range(200):
        pick = rng.integers(1, 11, size=10)
        idx = np.concatenate([np.flatnonzero(prep == p) for p in pick])
        bs.append(a_cl(D[idx], du[idx], k, 0))
    q = np.percentile(bs, [2.5, 50, 97.5])
    out["bootstrap"][k] = {"replicates": 200, "sd": float(np.std(bs)), "q2.5_50_97.5": q.tolist()}
    print(f"k={k:3d}: prep bootstrap sd {np.std(bs):.2f}, 2.5/50/97.5% {np.round(q, 2).tolist()}")
k0 = 10
a = float(np.mean(out["k_scan"][k0]))
sd = float(np.hypot(out["bootstrap"][k0]["sd"], DFV_SD))
out["headline"] = {"k": k0, "a0_cl": a, "dF_dec_K2": DFV - a, "dG_hyd_K2": -(DFV - a), "sd_combined": sd,
                   "dF_dec_K2_k_range": [DFV - float(np.mean(out["k_scan"][kk])) for kk in (2, 20)]}
print(f"headline k={k0}: a0_cl {a:.2f}; dF_dec^K2 = {DFV:.2f} - ({a:.2f}) = {DFV - a:.2f} +- {sd:.2f} kJ/mol "
      f"-> dG_hyd^K2 {-(DFV - a):.2f}; k=2..20 range of dF_dec {out['headline']['dF_dec_K2_k_range']}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
