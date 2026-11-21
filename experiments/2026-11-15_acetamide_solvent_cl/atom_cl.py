"""Design §7.5 (2026-11-15): atomic split of a_0^cl by the analytic eta integral over clusters.
  p_c(eta) ∝ p_c exp(-b eta <dU>_c);  A_i^cl = int_0^1 sum_c p_c(eta) <d_i>_c deta;  R^cl = int ... <q>_c
  sum_i A_i^cl + R^cl = a_0^cl.
Same frames, descriptors and k-means as cluster_a0.py (k = 10, seeds 0-9; prep bootstrap 200). Per-atom d_i, q from
score_k2_atoms.py (k2atoms_prep*.npz). Leg assembly with the MM path terms b_(k,i) of the acetamide MM leg
(2026-10-26_mm_bridge, rep1-3 mean):  f_i = sum_k b_(k,i) - A_i^cl,  f_rem = -R^cl.  0 model calls."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ruigengji/E3D/experiments/2026-11-13_next_route")
import cluster_test as ct  # noqa: E402

HERE = Path(__file__).resolve().parent
RT, D, du = ct.RT, ct.D, ct.du
BR = Path("/home/ruigengji/E3D/experiments/2026-10-26_mm_bridge/runs/acetamide")
NAMES = ["C0 methyl C", "C1 carbonyl C", "N2", "O3", "H4 methyl", "H5 methyl", "H6 methyl", "H7 (N)", "H8 (N)"]

da, q, dd = [], [], []
for p in range(1, 11):
    z = np.load(HERE / f"k2atoms_prep{p}.npz", allow_pickle=False)
    rows = json.load(open(f"/home/ruigengji/E3D/experiments/2026-11-07_head_calibration/mm/prep{p}_S0_r_s5.json"))["rows"]
    assert np.array_equal(z["frame"], [r["frame"] for r in rows])
    da.append(z["d_atom"]); q.append(z["q"]); dd.append(z["dU"])
da, q, dd = np.concatenate(da), np.concatenate(q), np.concatenate(dd)
assert np.max(np.abs(dd - du)) < 1e-6 and np.max(np.abs(da.sum(1) + q - dd)) < 1e-8
prep = np.repeat(np.arange(1, 11), 200)
ETA = np.linspace(0, 1, 2001)


def split(Dm, y, A, Q, k, seed):
    X = (Dm - Dm.mean(0)) / Dm.std(0)
    lab, _ = ct.kmeans(X, k, np.random.default_rng(seed))
    ids = [j for j in range(k) if (lab == j).any()]
    pc = np.array([(lab == j).mean() for j in ids])
    mu = np.array([y[lab == j].mean() for j in ids])
    mA = np.array([A[lab == j].mean(0) for j in ids])
    mQ = np.array([Q[lab == j].mean() for j in ids])
    a = ct.a0(mu, pc)
    lw = np.log(pc)[None, :] - ETA[:, None] * mu[None, :] / RT
    w = np.exp(lw - lw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)                                     # p_c(eta)
    Ai = np.trapezoid(w @ mA, ETA, axis=0)
    R = float(np.trapezoid(w @ mQ, ETA))
    return a, Ai, R


K = 10
runs = [split(D, du, da, q, K, s) for s in range(10)]
a = np.mean([r[0] for r in runs]); Ai = np.mean([r[1] for r in runs], 0); R = np.mean([r[2] for r in runs])
closure = max(abs(r[1].sum() + r[2] - r[0]) for r in runs)
rng = np.random.default_rng(2026)
bsA, bsR = [], []
for _ in range(200):
    idx = np.concatenate([np.flatnonzero(prep == p) for p in rng.integers(1, 11, size=10)])
    _, A_, R_ = split(D[idx], du[idx], da[idx], q[idx], K, 0)
    bsA.append(A_); bsR.append(R_)
sdA, sdR = np.std(bsA, 0), float(np.std(bsR))
# MM path terms b_(k,i), rep1-3
b = np.zeros((3, 9)); bar = np.zeros(3)
for r in (1, 2, 3):
    for k in (1, 2):
        j = json.load(open(BR / f"rep{r}/atom_deriv_G{k}.json"))
        for at, v in zip(j["atoms"], j["b_atom"]):
            b[r - 1, at] += v
        bar[r - 1] += j["bar"] if not isinstance(j["bar"], dict) else j["bar"]["total"]
bm, bs = b.mean(0), b.std(0, ddof=1)
f = bm - Ai
dFV = 34.13
print(f"k={K}: a0_cl {a:.2f}; sum_i A_i + R - a0_cl max over seeds {closure:.1e}")
print(f"R^cl {R:+.2f} (prep bootstrap sd {sdR:.2f});  sum_i A_i^cl {Ai.sum():+.2f}")
print(f"{'atom':16s} {'b (MM path)':>14s} {'A_i^cl':>14s} {'f_i = b - A':>12s}")
for i in range(9):
    print(f"{NAMES[i]:16s} {bm[i]:+8.2f} ({bs[i]:.2f}) {Ai[i]:+8.2f} ({sdA[i]:.2f}) {f[i]:+10.2f}")
print(f"sum_i f_i {f.sum():+.2f};  f_rem = -R^cl {-R:+.2f};  sum f + f_rem {f.sum() - R:+.2f}")
print(f"dF_dec^K2 (BAR) = {dFV:.2f} - ({a:.2f}) = {dFV - a:+.2f};  eps_total = BAR-based minus (sum f + f_rem) "
      f"{dFV - a - (f.sum() - R):+.2f}  (= MM BAR - sum b = r_MM {dFV - bm.sum():+.2f})")
out = {"k": K, "a0_cl": a, "R_cl": R, "R_cl_sd": sdR, "A_cl": Ai.tolist(), "A_cl_sd": sdA.tolist(), "closure_max": closure,
       "b_mean": bm.tolist(), "b_sd_reps": bs.tolist(), "f_i": f.tolist(), "f_rem": -R, "dF_dec_K2_BAR": dFV - a,
       "sum_f_plus_rem": float(f.sum() - R), "atoms": NAMES}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
