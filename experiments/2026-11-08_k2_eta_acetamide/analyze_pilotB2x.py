"""B2 extended to 2000 sweeps: per-start a_0^K2 etc. using the first N sweeps (N = 500, 1000, 1500, 2000),
discarding the first 20% of N. Ladders validated by k2_exchange.read_ladder; files by explicit path. Report only."""

import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ETA = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc")
sys.path.insert(0, str(ETA))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import k2_exchange as kx  # noqa: E402
from k2_report import TARGET, _entry, summarize  # noqa: E402

MM_REF = -11.56
NS = (500, 1000, 1500, 2000)


def main():
    from pymbar import timeseries
    data = {}
    for p in (1, 2, 3, 4):
        m, z = kx.read_ladder(ETA / f"runs/acetamide/k2ladder_S0_prep{p}_pilotB2x2000.npz")
        data[p] = (m, z)
    m0 = data[1][0]
    etas, na = list(map(float, m0["etas"])), len(m0["ligand_system_indices"])
    target = {k: m0.get(k) for k in TARGET if k != "eta"}
    out = {"MM_reference_eta0": MM_REF, "continuations": {p: data[p][0]["continuations"] for p in data},
           "by_N": []}
    for p, (m, z) in data.items():           # integration work around the coordinate continuation (sweep 500 -> 501)
        dH = np.asarray(z["dH"])
        fin = np.isfinite(dH)
        out.setdefault("dH_mean_before_after_501", {})[p] = [float(dH[400:500][fin[400:500]].mean()),
                                                              float(dH[500:600][fin[500:600]].mean())]
    for N in NS:
        n0 = int(0.2 * N)
        rows, details, starts, diag = {}, [], [], {}
        for p, (m, z) in data.items():
            s = f"prep{p}"
            starts.append(s)
            d = {}
            for k, e in enumerate(etas):
                x = np.c_[z["label_d_atom"][n0:N, k], z["label_q"][n0:N, k]]
                du = z["label_dU"][n0:N, k]
                details.append(_entry((e, s), x, du, None, None, na, s))
                rows[e, s] = x
                if k in (0, len(etas) - 1):
                    g = float(timeseries.statistical_inefficiency(du)) if du.std() > 0 else 1.0
                    d[f"eta{e:g}"] = {"mean_dU": float(du.mean()), "n_eff": len(du) / g}
            diag[s] = d
        r = summarize(rows, details, target, na, etas, starts, 0.2, 0, 0, f"first {N} sweeps")
        a = [x["a_BAR"] for x in r["per_start"]]
        e0 = [diag[s]["eta0"]["mean_dU"] for s in starts]
        out["by_N"].append({
            "N": N, "per_start_a_BAR": a, "sd_a": float(np.std(a, ddof=1)), "range_a": float(max(a) - min(a)),
            "pooled_a_BAR": r["a_BAR"], "pooled_R": r["R_TI"], "per_start_R": [x["R_TI"] for x in r["per_start"]],
            "eps_eta": r["eps_eta_BAR_minus_atom_plus_R_TI"], "pooled_A": r["A_H_atom_TI"],
            "per_start_A": [x["A_H_atom_TI"] for x in r["per_start"]],
            "eta0_mean_dU": e0, "eta0_sd_across_starts": float(np.std(e0, ddof=1)),
            "eta1_n_eff": [diag[s]["eta1"]["n_eff"] for s in starts]})
    (HERE / "report_pilotB2x2000.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
