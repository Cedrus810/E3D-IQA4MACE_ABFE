"""Read-only: how many MLP-scored frames per cluster does a_0^cl (design §7.3.1) need?
k = 10 clusters (k-means seed 0 on the MM descriptors of cluster_a0.py); populations p_c from all 2000 MM frames (MM only);
cluster energy = mean dU of n randomly chosen frames per cluster (MLP calls = k*n); 500 random draws per n.
Compared with a_0^cl using every frame (n = all). 0 model calls (the 2000 frames are already scored)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ruigengji/E3D/experiments/2026-11-13_next_route")
import cluster_test as ct  # noqa: E402

RT, D, du = ct.RT, ct.D, ct.du
X = (D - D.mean(0)) / D.std(0)
lab, _ = ct.kmeans(X, 10, np.random.default_rng(0))
ids = [j for j in range(10) if (lab == j).any()]
pc = np.array([(lab == j).mean() for j in ids])
full = ct.a0(np.array([du[lab == j].mean() for j in ids]), pc)
print(f"k=10 (seed 0): cluster sizes {[int((lab == j).sum()) for j in ids]}; a0_cl with all frames {full:.2f}")
rng = np.random.default_rng(7)
out = {"a0_all_frames": full, "n": {}}
for n in (1, 2, 5, 10, 20, 50):
    est = []
    for _ in range(500):
        mu = [du[rng.choice(np.flatnonzero(lab == j), size=min(n, (lab == j).sum()), replace=False)].mean() for j in ids]
        est.append(ct.a0(np.array(mu), pc))
    est = np.array(est)
    out["n"][n] = {"mlp_calls": 10 * n, "mean": float(est.mean()), "sd": float(est.std()),
                   "q2.5_97.5": np.percentile(est, [2.5, 97.5]).tolist()}
    print(f"n={n:3d} per cluster ({10 * n:4d} MLP calls): a0_cl mean {est.mean():.2f}, sd {est.std():.2f}, "
          f"95% {np.round(np.percentile(est, [2.5, 97.5]), 2).tolist()}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
