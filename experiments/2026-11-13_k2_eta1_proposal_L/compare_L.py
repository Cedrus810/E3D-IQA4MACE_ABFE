"""Compare the eta=1 K2 chains with L=20 vs L=5 (PLAN.md). Read only; no model, no MD.

Per chain, over the recorded states S_1..S_200 (state after each cycle; rejected cycles repeat the state and count as
zero movement), per model call t -> t+1:
  acceptance, longest rejection run, proposal dH (MM energy error) and proposal ddU = dU(prop) - dU(current);
  Omega water O displacement (waters in Omega at t), water dipole angle change, Omega identity changes;
  ligand O / N coordination (water O within 0.35 nm) and H-bonds on O (water H within 0.25 nm), their per-call change;
  ligand geometric-centre displacement.
Lagged: Omega water O displacement over 10 calls and net S_1 -> S_200. Distances to the ligand use the minimum image;
displacements use the continuous (unwrapped) trajectory.
"""

import json
from pathlib import Path

import numpy as np

RUNS = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc/runs/acetamide")
HERE = Path(__file__).resolve().parent
N_LIG, LIG_N, LIG_O = 9, 2, 3          # acetamide atoms (topology_solvent.cif): 2 = N, 3 = O


def mic(d, box):
    return d - box * np.round(d / box)


def chain_stats(f):
    z = np.load(f, allow_pickle=False)
    x = np.asarray(z["xyz"], np.float64)                       # (T, n, 3) nm
    assert np.array_equal(np.asarray(z["xyz_cycles"]), np.arange(1, len(x) + 1))
    box = np.diag(np.asarray(z["box"], np.float64)) if np.ndim(z["box"]) == 2 else np.asarray(z["box"], np.float64)
    acc = np.asarray(z["acc"], bool)
    du = np.asarray(z["dU"], np.float64)
    cl = np.asarray(z["cluster_system_indices"])
    wO = cl[:, N_LIG::3]                                        # (T, 50) water O atom indices of Omega
    assert np.all((wO - N_LIG) % 3 == 0)
    prop_du = np.asarray(z["prop_C_bb"]) - np.asarray(z["prop_C_MM"]).reshape(len(du), -1).sum(axis=1)
    cur = np.r_[np.nan, du[:-1]]
    T = len(x)
    allO = np.arange(N_LIG, x.shape[1], 3)

    def dipole(xx, o):
        v = 0.5 * (xx[o + 1] + xx[o + 2]) - xx[o]
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def coord(xx):
        dO = np.linalg.norm(mic(xx[allO] - xx[LIG_O], box), axis=1)
        dN = np.linalg.norm(mic(xx[allO] - xx[LIG_N], box), axis=1)
        hs = np.r_[allO + 1, allO + 2]
        dH = np.linalg.norm(mic(xx[hs] - xx[LIG_O], box), axis=1)
        return (dO < 0.35).sum(), (dN < 0.35).sum(), (dH < 0.25).sum()

    co = np.array([coord(x[t]) for t in range(T)])
    step = {"water_O_disp_nm": [], "dipole_deg": [], "omega_changes": [], "lig_centre_nm": []}
    for t in range(T - 1):
        o = wO[t]
        step["water_O_disp_nm"].append(np.linalg.norm(x[t + 1, o] - x[t, o], axis=1).mean())
        c = np.clip((dipole(x[t + 1], o) * dipole(x[t], o)).sum(axis=1), -1, 1)
        step["dipole_deg"].append(np.degrees(np.arccos(c)).mean())
        step["omega_changes"].append(len(np.setdiff1d(wO[t + 1], o)))
        step["lig_centre_nm"].append(np.linalg.norm(x[t + 1, :N_LIG].mean(0) - x[t, :N_LIG].mean(0)))
    lag10 = [np.linalg.norm(x[t + 10, wO[t]] - x[t, wO[t]], axis=1).mean() for t in range(T - 10)]
    runs, r = [], 0
    for a in acc:
        r = 0 if a else r + 1
        runs.append(r)
    dco = np.abs(np.diff(co, axis=0))
    fin = np.isfinite(np.asarray(z["dH"], np.float64))
    return {
        "acceptance": float(acc.mean()), "longest_reject_run": int(max(runs)), "accepted_calls": int(acc.sum()),
        "prop_dH_mean": float(np.asarray(z["dH"])[fin].mean()),
        "prop_ddU_mean": float(np.nanmean(prop_du[1:] - cur[1:])), "prop_ddU_sd": float(np.nanstd(prop_du[1:] - cur[1:])),
        "dU_first": float(du[0]), "dU_mean_1_50": float(du[:50].mean()), "dU_mean_151_200": float(du[150:].mean()),
        "dU_last": float(du[-1]),
        **{f"per_call_{k}": float(np.mean(v)) for k, v in step.items()},
        "water_O_disp_lag10_nm": float(np.mean(lag10)),
        "water_O_net_S1_S200_nm": float(np.linalg.norm(x[-1, wO[0]] - x[0, wO[0]], axis=1).mean()),
        "lig_centre_net_S1_S200_nm": float(np.linalg.norm(x[-1, :N_LIG].mean(0) - x[0, :N_LIG].mean(0))),
        "coord_O_N_HbO_mean": co.mean(0).tolist(), "coord_O_N_HbO_first_last": [co[0].tolist(), co[-1].tolist()],
        "per_call_abs_dcoord_O_N_HbO": dco.mean(0).tolist(),
        "calls_with_any_coord_change": int((dco.sum(axis=1) > 0).sum()),
    }


def main():
    out = {}
    for p in (1, 2, 3, 4):
        for L in (20, 5):
            out[f"p{p}_L{L}"] = chain_stats(RUNS / f"k2chain_S0_eta1.000_B2xp{p}s2000_Lcmp_L{L}.npz")
    keys = list(out["p1_L20"])
    for L in (20, 5):
        out[f"mean_L{L}"] = {k: (np.mean([out[f"p{p}_L{L}"][k] for p in (1, 2, 3, 4)], axis=0).tolist())
                             for k in keys}
    (HERE / "compare_L.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in keys:
        row = " | ".join(f"{np.round(out[f'p{p}_L20'][k], 4)} / {np.round(out[f'p{p}_L5'][k], 4)}" for p in (1, 2, 3, 4))
        print(f"{k:32s} {row}")


if __name__ == "__main__":
    main()
