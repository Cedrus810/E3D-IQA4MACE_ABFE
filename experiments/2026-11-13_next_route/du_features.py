"""Read-only: how much of dU_K2 = C_bb - C_MM is captured by MM-computable coordinates?
Data: 2000 MM frames (head_calibration step 2, rows dU = bb_minus_MM) and the B2x ladder saves (4 ladders x 200 saves x
11 walkers, all eta labels; dU of the saved walker state). Features: ligand C=O, C-N, C-C bond lengths; water O within
0.35 nm of ligand O / N; water H within 0.25 nm of ligand O; water O within 0.25 nm of the two amide H.
Linear least squares fitted on all configurations; R^2 and residual sd in RT reported overall and per subset."""
import json
from pathlib import Path

import numpy as np

HC = Path("/home/ruigengji/E3D/experiments/2026-11-07_head_calibration/mm")
LAD = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc/runs/acetamide")
RT = 0.0083144626 * 298.15
NL, C0, C1, N2, O3, H7, H8 = 9, 0, 1, 2, 3, 7, 8


def mic(d, box):
    return d - box * np.round(d / box)


def feats(x, box):
    wO = np.arange(NL, x.shape[0], 3)
    wH = np.r_[wO + 1, wO + 2]

    def n_within(a, idx, cut):
        return int((np.linalg.norm(mic(x[idx] - x[a], box), axis=1) < cut).sum())
    b = lambda i, j: np.linalg.norm(x[i] - x[j]) * 10
    return [b(C1, O3), b(C1, N2), b(C0, C1), n_within(O3, wO, 0.35), n_within(N2, wO, 0.35),
            n_within(O3, wH, 0.25), n_within(H7, wO, 0.25), n_within(H8, wO, 0.25)]


NAMES = ["r_CO", "r_CN", "r_CC", "nO_wat", "nN_wat", "HB_on_O", "HB_H7", "HB_H8"]
rows = []                                    # (source, eta, dU, features)
for p in range(1, 11):
    z = np.load(HC / f"prep{p}_S0.npz", allow_pickle=False)
    box = np.diag(z["box"]) if np.ndim(z["box"]) == 2 else np.asarray(z["box"])
    xyz = np.asarray(z["xyz"])                                    # read once
    for r in json.load(open(HC / f"prep{p}_S0_r_s5.json"))["rows"]:
        rows.append(("MM", 0.0, r["bb_minus_MM"], feats(np.asarray(xyz[r["frame"]], np.float64), box)))
for p in (1, 2, 3, 4):
    z = np.load(LAD / f"k2ladder_S0_prep{p}_pilotB2x2000.npz", allow_pickle=False)
    m = json.loads(str(z["meta"]))
    box = np.diag(np.asarray(m["box_nm"])) if np.ndim(m["box_nm"]) == 2 else np.asarray(m["box_nm"])
    etas, perm = np.asarray(m["etas"], float), np.asarray(z["perm"])
    xyz, dU = np.asarray(z["xyz"]), np.asarray(z["dU"])          # read once
    for i, s in enumerate(np.asarray(z["xyz_sweeps"])):
        lab = np.empty(len(etas))
        lab[perm[s - 1]] = etas                                   # eta label held by each walker after sweep s
        for w in range(len(etas)):
            rows.append((f"lad{p}", lab[w], float(dU[s - 1, w]), feats(np.asarray(xyz[i, w], np.float64), box)))
src = np.array([r[0] for r in rows]); eta = np.array([r[1] for r in rows])
y = np.array([r[2] for r in rows]); X = np.array([r[3] for r in rows], float)
A = np.c_[X, np.ones(len(y))]
coef = np.linalg.lstsq(A, y, rcond=None)[0]
res = y - A @ coef
out = {"n": len(y), "coef_kJmol_per_unit": dict(zip(NAMES + ["const"], coef.tolist()))}
print("coef:", {k: round(v, 1) for k, v in out["coef_kJmol_per_unit"].items()})
for name, sel in [("all", np.ones(len(y), bool)), ("MM frames", src == "MM"), ("ladder eta=0", (src != "MM") & (eta == 0)),
                  ("ladder eta 0.5", (src != "MM") & (eta == 0.5)), ("ladder eta=1", (src != "MM") & (eta == 1))]:
    r2 = 1 - (res[sel] ** 2).sum() / ((y[sel] - y[sel].mean()) ** 2).sum()
    d = {"n": int(sel.sum()), "dU_mean": float(y[sel].mean()), "dU_sd_RT": float(y[sel].std() / RT),
         "resid_sd_RT": float(res[sel].std() / RT), "R2_within": float(r2),
         "feature_means": dict(zip(NAMES, X[sel].mean(0).round(3).tolist()))}
    out[name] = d
    print(f"{name:14s} n={d['n']:5d} dU {d['dU_mean']:7.1f}  sd {d['dU_sd_RT']:.2f} RT  resid sd {d['resid_sd_RT']:.2f} RT  "
          f"R2 {r2:.2f}  means {d['feature_means']}")
# bonds-only and water-only fits on the pooled data
for name, cols in [("bonds only", [0, 1, 2]), ("water only", [3, 4, 5, 6, 7])]:
    Ab = np.c_[X[:, cols], np.ones(len(y))]
    rb = y - Ab @ np.linalg.lstsq(Ab, y, rcond=None)[0]
    out[name] = {"R2": float(1 - (rb ** 2).sum() / ((y - y.mean()) ** 2).sum()), "resid_sd_RT": float(rb.std() / RT)}
    print(f"{name}: R2 {out[name]['R2']:.2f}, resid sd {out[name]['resid_sd_RT']:.2f} RT")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")

# within-subset fits (each subset fitted on itself): best linear capture inside one ensemble
RT_ = RT
for name, sel in [("MM frames", src == "MM"), ("ladder eta=0", (src != "MM") & (eta == 0)),
                  ("ladder eta=1", (src != "MM") & (eta == 1))]:
    for tag, cols in [("all features", list(range(8))), ("bonds only", [0, 1, 2]), ("water only", [3, 4, 5, 6, 7])]:
        As = np.c_[X[sel][:, cols], np.ones(sel.sum())]
        rs = y[sel] - As @ np.linalg.lstsq(As, y[sel], rcond=None)[0]
        print(f"within {name:13s} {tag:13s}: R2 {1 - rs.var() / y[sel].var():.2f}, sd {y[sel].std() / RT_:.2f} -> "
              f"resid sd {rs.std() / RT_:.2f} RT")
