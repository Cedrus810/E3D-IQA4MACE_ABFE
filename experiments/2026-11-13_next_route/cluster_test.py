"""Read-only test of 'cluster the MM frames, relabel only cluster representatives with the MLP'.
2000 already-relabelled MM frames (head_calibration step 2). Cluster on MM-computable descriptors (ligand bond lengths,
O/N water coordination, H-bond counts, MM point-charge field |E|^2 at the 9 ligand atoms and along C=O, C_MM),
standardized, k-means (k = 10, 50, 200; 5 seeds). Representative = frame nearest the centroid; a0 from representatives
weighted by cluster population, compared with a0 over all 2000 frames. Also the within-cluster sd of dU. 0 model calls."""
import json
import math
from pathlib import Path

import numpy as np

HC = Path("/home/ruigengji/E3D/experiments/2026-11-07_head_calibration/mm")
RT = 0.0083144626 * 298.15
NL, QO, QH, CUT, C0, C1, N2, O3, H7, H8 = 9, -0.834, 0.417, 1.0, 0, 1, 2, 3, 7, 8


def mic(d, box):
    return d - box * np.round(d / box)


def desc(x, box):
    wO = np.arange(NL, x.shape[0], 3)
    E = np.zeros((NL, 3))
    for i in range(NL):
        dO = x[wO] - x[i]
        sh = box * np.round(dO / box)
        sel = np.linalg.norm(dO - sh, axis=1) < CUT
        for k, q in ((0, QO), (1, QH), (2, QH)):
            r = x[wO[sel] + k] - sh[sel] - x[i]
            E[i] += (-q * r / np.linalg.norm(r, axis=1)[:, None] ** 3).sum(axis=0)
    u = (x[O3] - x[C1]) / np.linalg.norm(x[O3] - x[C1])
    n = lambda a, idx, c: (np.linalg.norm(mic(x[idx] - x[a], box), axis=1) < c).sum()
    wH = np.r_[wO + 1, wO + 2]
    b = lambda i, j: np.linalg.norm(x[i] - x[j])
    return np.r_[b(C1, O3), b(C1, N2), b(C0, C1), n(O3, wO, .35), n(N2, wO, .35), n(O3, wH, .25), n(H7, wO, .25),
                 n(H8, wO, .25), (E ** 2).sum(1), E[O3] @ u, E[C1] @ u]


def a0(du, w=None):
    w = np.ones(len(du)) if w is None else np.asarray(w, float)
    m = du.min()
    return float(-RT * math.log((w * np.exp(-(du - m) / RT)).sum() / w.sum()) + m)


def kmeans(X, k, rng, it=100):
    c = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        lab = ((X[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab, c


D, du = [], []
for p in range(1, 11):
    z = np.load(HC / f"prep{p}_S0.npz", allow_pickle=False)
    box = np.diag(z["box"]) if np.ndim(z["box"]) == 2 else np.asarray(z["box"])
    xyz = np.asarray(z["xyz"])
    for r in json.load(open(HC / f"prep{p}_S0_r_s5.json"))["rows"]:
        D.append(np.r_[desc(np.asarray(xyz[r["frame"]], np.float64), box), float(np.sum(r["C_MM"]))])
        du.append(r["bb_minus_MM"])
D, du = np.array(D), np.array(du)
X = (D - D.mean(0)) / D.std(0)
full = a0(du)
print(f"all 2000 frames: a0 {full:.2f} kJ/mol (MLP calls 2000)")
out = {"a0_all": full, "k": {}}
for k in (10, 50, 200):
    est, wsd = [], []
    for seed in range(5):
        lab, c = kmeans(X, k, np.random.default_rng(seed))
        reps, pops = [], []
        for j in range(k):
            idx = np.flatnonzero(lab == j)
            if not len(idx):
                continue
            reps.append(idx[((X[idx] - c[j]) ** 2).sum(1).argmin()])
            pops.append(len(idx))
            if len(idx) > 1:
                wsd.append(du[idx].std() / RT)
        est.append(a0(du[reps], pops))
    out["k"][k] = {"a0_representatives": est, "within_cluster_dU_sd_RT_median": float(np.median(wsd))}
    print(f"k={k:3d} (MLP calls {k}): a0 from representatives {np.round(est, 2).tolist()}  "
          f"vs all {full:.2f}; median within-cluster sd of dU {np.median(wsd):.2f} RT (overall {du.std() / RT:.2f})")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
