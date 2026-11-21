"""Read-only diagnostic of the eta=1 drift in the B2x ladders (no model / MM calls, no MD).

Compares, for the eta=1 and eta=0 label views of the 4 B2x ladders (500-sweep blocks) and for independent MM S0 frames
(head_calibration step 2, prep1-4, every 10th saved frame):
  energies  C_bb, C_MM (Coulomb, LJ), dU_K2 = C_bb - C_MM, q = C_bb - sum C_H, V (MM potential of the walker state)
  structure min ligand-water distance; water O within 3.5 A of ligand O / N; water H within 2.5 A of ligand O;
            ligand amide H within 2.5 A of a water O; ligand heavy-atom geometry (bond lengths, angles)
Energies come from the per-sweep records; structure from saved full-box snapshots (every 10 sweeps).
"""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ETA = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc")
HC = Path("/home/ruigengji/E3D/experiments/2026-11-07_head_calibration")
sys.path.insert(0, str(ETA))
import eta_hmc as eh  # noqa: E402
import k2_exchange as kx  # noqa: E402

leg = eh.local_E.Leg("acetamide")
LIG = np.asarray(leg.lig)
Z = leg.top[3]
BOX = np.diag(np.asarray(leg.top[2]))                      # nm
WATER_O = np.flatnonzero((Z == 8) & ~np.isin(np.arange(len(Z)), LIG))
WATER_H = np.flatnonzero((Z == 1) & ~np.isin(np.arange(len(Z)), LIG))
O_LIG, N_LIG = int(LIG[Z[LIG] == 8][0]), int(LIG[Z[LIG] == 7][0])


def mind(a, b):
    d = b[None, :, :] - a[:, None, :]
    d -= BOX * np.round(d / BOX)
    return np.sqrt((d ** 2).sum(-1))


def structure(x):
    """x: full box (nm). Distances reported in Angstrom."""
    lig = x[LIG]
    amide_h = [i for i in LIG if Z[i] == 1 and np.linalg.norm(x[i] - x[N_LIG]) < 0.12]
    d_all = mind(lig, x[np.r_[WATER_O, WATER_H]])
    return {"min_lig_water_A": 10 * float(d_all.min()),
            "nO_near_Olig": int((mind(x[[O_LIG]], x[WATER_O]) < 0.35).sum()),
            "nO_near_Nlig": int((mind(x[[N_LIG]], x[WATER_O]) < 0.35).sum()),
            "nH_on_Olig": int((mind(x[[O_LIG]], x[WATER_H]) < 0.25).sum()),
            "n_amideH_donating": int((mind(x[amide_h], x[WATER_O]) < 0.25).any(1).sum()),
            "C_O_A": 10 * float(np.linalg.norm(x[O_LIG] - x[LIG[1]])),
            "C_N_A": 10 * float(np.linalg.norm(x[N_LIG] - x[LIG[1]])),
            "C_C_A": 10 * float(np.linalg.norm(x[LIG[0]] - x[LIG[1]]))}


def summarize(rows):
    keys = rows[0].keys()
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in keys}


def main():
    out = {"blocks": {}, "MM": {}}
    for p in (1, 2, 3, 4):
        m, z = kx.read_ladder(ETA / f"runs/acetamide/k2ladder_S0_prep{p}_pilotB2x2000.npz")
        perm, xs = np.asarray(z["perm"]), np.asarray(z["xyz_sweeps"])
        for k, e in ((10, 1.0), (0, 0.0)):
            for b in range(4):
                sl = slice(500 * b, 500 * (b + 1))
                w = perm[sl, k]
                idx = np.arange(sl.start, sl.stop)
                cmm = z["C_MM"][idx, w]                          # [n, 9, 2]
                en = {"C_bb": z["C_bb"][idx, w], "C_MM_coul": cmm[..., 0].sum(-1), "C_MM_lj": cmm[..., 1].sum(-1),
                      "dU": z["dU"][idx, w], "q": z["q"][idx, w], "V": z["V"][idx, w]}
                snaps = [i for i, s in enumerate(xs) if sl.start < s <= sl.stop]
                st = [structure(np.asarray(z["xyz"][i, perm[xs[i] - 1, k]], np.float64)) for i in snaps]
                key = f"eta{e:g}_block{b + 1}"
                d = out["blocks"].setdefault(key, {"energy": {}, "structure_rows": []})
                for kk, v in en.items():
                    d["energy"].setdefault(kk, []).extend(np.asarray(v, float).tolist())
                d["structure_rows"].extend(st)
    for key, d in out["blocks"].items():
        d["energy"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in d["energy"].items()}
        d["structure"] = summarize(d.pop("structure_rows"))
    rows, en = [], {"C_bb": [], "C_MM": [], "dU_bb": [], "r": []}
    for p in (1, 2, 3, 4):
        with np.load(HC / f"mm/prep{p}_S0.npz") as z:
            xyz = z["xyz"]
        for f in range(0, len(xyz), 10):
            rows.append(structure(np.asarray(xyz[f], np.float64)))
        for r in json.loads((HC / f"mm/prep{p}_S0_r_s5.json").read_text())["rows"]:
            en["C_bb"].append(r["C_bb"]); en["C_MM"].append(r["C_MM"]); en["dU_bb"].append(r["bb_minus_MM"]); en["r"].append(r["r"])
    out["MM"]["structure"] = summarize(rows)
    out["MM"]["energy"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in en.items()}
    out["MM"]["note"] = "energies: 2000 step-2 frames (every 10 ps); C_MM is Coulomb + LJ; r = C_H - C_bb (= -q)"
    (HERE / "diag_eta1.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
