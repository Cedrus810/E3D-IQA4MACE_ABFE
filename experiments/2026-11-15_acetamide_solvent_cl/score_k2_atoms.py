"""Per-atom K2 scoring of the 2000 MM frames used by cluster_a0.py (head_calibration step 2, every 10 ps), for the
atomic split of a_0^cl: d_i = cH_i - cMM_i and q = C_bb - sum_i cH_i with sum_i d_i + q = dU_K2 (k2_energy.ModelEnergyK2).
The existing rows hold only totals. Each frame's dU is checked against the stored bb_minus_MM (same frame, step2_eval).

python score_k2_atoms.py PREP [DEVICE] [--frames N]     (run with cwd = experiments/2026-10-25_eta_hmc)
Output: k2atoms_prep{PREP}.npz next to this script (partial file every 20 frames; rerun resumes). 0 MD.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ETA = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc")
sys.path.insert(0, str(ETA))
import eta_hmc as eh  # noqa: E402
import k2_energy as k2  # noqa: E402

HC = Path("/home/ruigengji/E3D/experiments/2026-11-07_head_calibration/mm")
HERE = Path(__file__).resolve().parent
HEAD = "/home/ruigengji/E3D/runs/polar-M/ckpt/joint_organic_n50000_c10000_lampool400_solvent_es_resp_v2_h256_s104000_nvar_N.pt"
BB = "/home/ruigengji/MLP/mace/MACE-POLAR-1-M.model"


def save(path, d):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in d.items() if k != "meta"}, meta=json.dumps(d["meta"]))
    tmp.replace(path)


def main(a):
    rows = json.loads((HC / f"prep{a.prep}_S0_r_s5.json").read_text())["rows"]
    if a.frames:
        rows = rows[:a.frames]
    out = HERE / f"k2atoms_prep{a.prep}{a.tag}.npz"
    part = out.with_name(out.stem + ".partial.npz")
    if out.exists():
        print(f"{out.name}: complete, skipped")
        return
    keys = ("frame", "dU", "d_atom", "q", "C_bb", "C_MM", "dU_stored")
    d = {k: [] for k in keys}
    if part.exists():
        with np.load(part, allow_pickle=False) as z:
            d = {k: list(z[k]) for k in keys}
    leg = eh.local_E.Leg("acetamide")
    me = k2.ModelEnergyK2(leg, 0, head=HEAD, backbone=BB, device=a.device)
    with np.load(HC / f"prep{a.prep}_S0.npz", allow_pickle=False) as z:
        xyz = np.asarray(z["xyz"], np.float64)
    meta = {"source": str(HC / f"prep{a.prep}_S0.npz"), "rows": str(HC / f"prep{a.prep}_S0_r_s5.json"),
            "identity": me.identity, "device": a.device, "units": "kJ/mol"}
    t0 = time.perf_counter()
    for r in rows[len(d["frame"]):]:
        du = me(xyz[r["frame"]])
        c = me.last_components
        for k, v in (("frame", r["frame"]), ("dU", du), ("d_atom", c["d_atom"]), ("q", float(c["q"])),
                     ("C_bb", float(c["C_bb"])), ("C_MM", float(np.sum(c["C_MM"]))), ("dU_stored", r["bb_minus_MM"])):
            d[k].append(v)
        n = len(d["frame"])
        if n % 20 == 0:
            save(part, {**d, "meta": meta})
            print(f"prep{a.prep}: {n}/{len(rows)} frames; max|dU - stored| "
                  f"{np.max(np.abs(np.subtract(d['dU'], d['dU_stored']))):.2e}; "
                  f"{(time.perf_counter() - t0) / max(me.calls, 1):.2f} s/frame", flush=True)
    dd = {k: np.asarray(v) for k, v in d.items()}
    assert np.allclose(dd["d_atom"].sum(1) + dd["q"], dd["dU"], rtol=0, atol=1e-8)
    meta["max_abs_dU_minus_stored"] = float(np.max(np.abs(dd["dU"] - dd["dU_stored"])))
    save(out, {**dd, "meta": meta})
    part.unlink(missing_ok=True)
    print(f"{out.name}: {len(dd['frame'])} frames; max|dU - stored| {meta['max_abs_dU_minus_stored']:.2e}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prep", type=int)
    ap.add_argument("device", nargs="?", default="cuda")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--tag", default="")
    main(ap.parse_args())
