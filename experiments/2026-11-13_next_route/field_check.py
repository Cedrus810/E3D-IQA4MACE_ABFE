"""Read-only: does the MM point-charge electric field at the ligand atoms capture dU_K2 = C_bb - C_MM?
Field at each ligand atom from TIP3P charges (O -0.834, H +0.417; system_solvent.xml) of whole waters whose O lies
within 1.0 nm (minimum image via O), in e/nm^2. Features: |E_i|^2 for the 9 ligand atoms, E along the C->O axis at O
and at carbonyl C, and C_MM (MM ligand-Omega coupling). Same data as du_features.py (2000 MM frames; B2x ladder saves).
Linear fits within each subset; R^2 and residual sd in RT. 0 model calls, 0 MD."""
import json
from pathlib import Path

import numpy as np

HC = Path("/home/ruigengji/E3D/experiments/2026-11-07_head_calibration/mm")
LAD = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc/runs/acetamide")
RT = 0.0083144626 * 298.15
NL, QO, QH, CUT = 9, -0.834, 0.417, 1.0
C1, O3 = 1, 3


def fields(x, box):
    wO = np.arange(NL, x.shape[0], 3)
    E = np.zeros((NL, 3))
    for i in range(NL):
        dO = x[wO] - x[i]
        shift = box * np.round(dO / box)                       # one image shift per water, taken from its O
        sel = np.linalg.norm(dO - shift, axis=1) < CUT
        for k, q in ((0, QO), (1, QH), (2, QH)):
            r = x[wO[sel] + k] - shift[sel] - x[i]               # from the water atom to ligand atom is -r
            d = np.linalg.norm(r, axis=1)
            E[i] += (-q * r / d[:, None] ** 3).sum(axis=0)
    u = x[O3] - x[C1]
    u /= np.linalg.norm(u)
    return np.r_[(E ** 2).sum(axis=1), E[O3] @ u, E[C1] @ u]


NAMES = [f"E2_{i}" for i in range(NL)] + ["E_O_along_CO", "E_C_along_CO"]
rows = []
for p in range(1, 11):
    z = np.load(HC / f"prep{p}_S0.npz", allow_pickle=False)
    box = np.diag(z["box"]) if np.ndim(z["box"]) == 2 else np.asarray(z["box"])
    xyz = np.asarray(z["xyz"])
    for r in json.load(open(HC / f"prep{p}_S0_r_s5.json"))["rows"]:
        cmm = float(np.sum(r["C_MM"]))
        rows.append(("MM", 0.0, r["bb_minus_MM"], cmm, fields(np.asarray(xyz[r["frame"]], np.float64), box)))
for p in (1, 2, 3, 4):
    z = np.load(LAD / f"k2ladder_S0_prep{p}_pilotB2x2000.npz", allow_pickle=False)
    m = json.loads(str(z["meta"]))
    box = np.diag(np.asarray(m["box_nm"])) if np.ndim(m["box_nm"]) == 2 else np.asarray(m["box_nm"])
    etas, perm = np.asarray(m["etas"], float), np.asarray(z["perm"])
    xyz, dU, CMM = np.asarray(z["xyz"]), np.asarray(z["dU"]), np.asarray(z["C_MM"])
    for i, s in enumerate(np.asarray(z["xyz_sweeps"])):
        lab = np.empty(len(etas))
        lab[perm[s - 1]] = etas
        for w in range(len(etas)):
            rows.append((f"lad{p}", lab[w], float(dU[s - 1, w]), float(CMM[s - 1, w].sum()),
                         fields(np.asarray(xyz[i, w], np.float64), box)))
src = np.array([r[0] for r in rows]); eta = np.array([r[1] for r in rows])
y = np.array([r[2] for r in rows]); cmm = np.array([r[3] for r in rows]); F = np.array([r[4] for r in rows])
out = {"n": len(y)}
for name, sel in [("MM frames", src == "MM"), ("ladder eta=0", (src != "MM") & (eta == 0)),
                  ("ladder eta=0.5", (src != "MM") & (eta == 0.5)), ("ladder eta=1", (src != "MM") & (eta == 1))]:
    d = {}
    for tag, X in [("C_MM only", cmm[sel, None]), ("field only", F[sel]), ("field + C_MM", np.c_[F[sel], cmm[sel]]),
                   ("E2 at O,N,C1 only", F[sel][:, [3, 2, 1]])]:
        A = np.c_[X, np.ones(sel.sum())]
        res = y[sel] - A @ np.linalg.lstsq(A, y[sel], rcond=None)[0]
        d[tag] = {"R2": float(1 - res.var() / y[sel].var()), "resid_sd_RT": float(res.std() / RT)}
    d["dU_sd_RT"] = float(y[sel].std() / RT)
    d["mean_E2_O_N_C1"] = F[sel][:, [3, 2, 1]].mean(0).tolist()
    out[name] = d
    print(f"{name:14s} n={int(sel.sum()):5d} sd {d['dU_sd_RT']:.2f} RT | " +
          " | ".join(f"{t}: R2 {v['R2']:.2f} (resid {v['resid_sd_RT']:.2f})" for t, v in d.items()
                     if isinstance(v, dict)))
# transfer: fit on MM frames, predict the ladder eta=1 mean shift
sel = src == "MM"
A = np.c_[F[sel], cmm[sel], np.ones(sel.sum())]
c = np.linalg.lstsq(A, y[sel], rcond=None)[0]
for e in (0.0, 0.5, 1.0):
    s2 = (src != "MM") & (eta == e)
    pred = np.c_[F[s2], cmm[s2], np.ones(s2.sum())] @ c
    out[f"MMfit_predict_eta{e}"] = {"pred_mean": float(pred.mean()), "obs_mean": float(y[s2].mean())}
    print(f"fit on MM frames -> ladder eta={e}: predicted mean dU {pred.mean():.1f}, observed {y[s2].mean():.1f}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
