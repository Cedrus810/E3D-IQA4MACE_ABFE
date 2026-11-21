"""Swap test on late eta=1 snapshots (CPU, 20 K2 queries, no MD).

For 5 snapshots per B2x ladder from the eta=1 label in sweeps 1501-2000: keep every water exactly, replace the ligand
by an MM-typical internal geometry (ligand of an independent step-2 MM frame, Kabsch-fitted on the 4 heavy atoms of
the snapshot ligand), and recompute dU_K2 = C_bb - C_MM with ModelEnergyK2. If the eta=1 drift lives in the ligand's
internal geometry, the swap removes most of it; if it lives in the water arrangement, it survives.
The swap changes MM intramolecular energy (not part of dU_K2); only the coupling terms are compared.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ETA = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc")
HC = Path("/home/ruigengji/E3D/experiments/2026-11-07_head_calibration")
sys.path.insert(0, str(ETA))
import eta_hmc as eh  # noqa: E402
import k2_energy as k2  # noqa: E402
import k2_exchange as kx  # noqa: E402


def kabsch_place(mobile, target_heavy, heavy):
    """Rigidly move `mobile` (ligand, nm) so its heavy atoms best fit target_heavy."""
    a, b = mobile[heavy], target_heavy
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1, 1, d]) @ vt
    return (mobile - ca) @ R + cb


def main():
    torch.set_num_threads(4)
    leg = eh.local_E.Leg("acetamide")
    lig = np.asarray(leg.lig)
    heavy = np.flatnonzero(leg.top[3][lig] > 1)
    with np.load(HC / "mm/prep1_S0.npz") as z:
        ref_lig = np.asarray(z["xyz"][500][lig], np.float64)          # an independent MM frame (1 ns into prep1)
    meta = None
    rows = []
    me = None
    for p in (1, 2, 3, 4):
        m, z = kx.read_ladder(ETA / f"runs/acetamide/k2ladder_S0_prep{p}_pilotB2x2000.npz")
        if me is None:
            me = k2.ModelEnergyK2(leg, 0, head=m["head"], backbone=m["backbone"], device="cpu")
            meta = me.identity
        xs, perm = np.asarray(z["xyz_sweeps"]), np.asarray(z["perm"])
        picks = [i for i, s in enumerate(xs) if s > 1500][::10][:5]
        for i in picks:
            s = int(xs[i])
            w = int(perm[s - 1, 10])
            x = np.asarray(z["xyz"][i, w], np.float64)
            du0 = me(x)
            c0 = me.last_components
            rec = {"prep": p, "sweep": s, "walker": w, "recorded_dU": float(z["dU"][s - 1, w]),
                   "dU": du0, "C_bb": float(c0["C_bb"]), "C_MM": float(c0["C_MM"].sum())}
            y = x.copy()
            y[lig] = kabsch_place(ref_lig, x[lig][heavy], heavy)
            du1 = me(y)
            c1 = me.last_components
            rec.update({"swap_dU": du1, "swap_C_bb": float(c1["C_bb"]), "swap_C_MM": float(c1["C_MM"].sum()),
                        "swap_heavy_rmsd_A": 10 * float(np.sqrt(((y[lig][heavy] - x[lig][heavy]) ** 2).sum(1).mean())),
                        "omega_same": bool(np.array_equal(c0["omega_water_resid"], c1["omega_water_resid"]))})
            rows.append(rec)
            print(json.dumps(rec), flush=True)
    (HERE / "diag_eta1_ligswap.json").write_text(json.dumps({"identity": meta, "rows": rows}, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
