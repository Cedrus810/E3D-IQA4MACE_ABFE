"""Read-only: 'cluster the MM frames, then thermodynamics'. Each cluster c gets the MM population p_c and the mean MLP
relabel <dU>_c of its frames; a0_k = -RT ln sum_c p_c exp(-b <dU>_c). k = 1 gives <dU>_MM; k = N (each frame its own
cluster) gives the per-frame reweighting -RT ln <exp(-b dU)>. Same 2000 frames and MM descriptors as cluster_test.py;
k-means with 5 seeds. 0 model calls."""
import json
from pathlib import Path

import numpy as np

import cluster_test as ct           # reuses its descriptors / kmeans / data (runs its module code once)

RT = ct.RT
X, du = ct.X, ct.du
out = {}
print(f"k=1: a0 = <dU>_MM = {du.mean():.2f};  k=N=2000: per-frame reweighting {ct.a0(du):.2f}  (kJ/mol)")
for k in (2, 5, 10, 20, 50, 100, 200, 500):
    est = []
    for seed in range(5):
        lab, _ = ct.kmeans(X, k, np.random.default_rng(seed))
        means = np.array([du[lab == j].mean() for j in range(k) if (lab == j).any()])
        pops = np.array([(lab == j).sum() for j in range(k) if (lab == j).any()])
        est.append(ct.a0(means, pops))
    out[k] = est
    print(f"k={k:4d}: a0 from cluster means {np.round(est, 2).tolist()}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
