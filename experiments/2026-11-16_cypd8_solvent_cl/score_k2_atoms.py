"""Per-atom K2 scoring of CypD-8 solvent-leg S0 MM frames for design §7.3.1 / §7.5 (MM clustering + thermodynamics).
Frames: experiments/2026-10-23_groupwise_dummy/runs/CyclophilinD_ligand-8/rep{REP}_S0.npz (500 frames, 1 ps apart, 300 K);
frames 0, STRIDE, 2*STRIDE, ... are scored. k2_energy.ModelEnergyK2: dU = C_bb - C_MM, d_i = cH_i - cMM_i,
q = C_bb - sum_i cH_i, sum_i d_i + q = dU. Adapted from 2026-11-15_acetamide_solvent_cl/score_k2_atoms.py
(system and frame source changed; no stored dU to compare against for CypD).

python score_k2_atoms.py REP [DEVICE] [--stride 10] [--frames N] [--tag T]   (cwd = experiments/2026-10-25_eta_hmc)
Output: k2atoms_rep{REP}{tag}.npz next to this script (partial file every 10 frames; rerun resumes). 0 MD.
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

SYS = "CyclophilinD_ligand-8"
SRC = Path("/home/ruigengji/E3D/experiments/2026-10-23_groupwise_dummy/runs") / SYS
HERE = Path(__file__).resolve().parent
HEAD = "/home/ruigengji/E3D/runs/polar-M/ckpt/joint_organic_n50000_c10000_lampool400_solvent_es_resp_v2_h256_s104000_nvar_N.pt"
BB = "/home/ruigengji/MLP/mace/MACE-POLAR-1-M.model"
KEYS = ("frame", "dU", "d_atom", "q", "C_bb", "C_MM")


def save(path, d, meta):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(d[k]) for k in KEYS}, meta=json.dumps(meta))
    tmp.replace(path)


def main(a):
    out = HERE / f"k2atoms_rep{a.rep}{a.tag}.npz"
    part = out.with_name(out.stem + ".partial.npz")
    if out.exists():
        print(f"{out.name}: complete, skipped")
        return
    with np.load(SRC / f"rep{a.rep}_S0.npz", allow_pickle=False) as z:
        xyz = np.asarray(z["xyz"], np.float64)
        assert int(z["state"]) == 0 and not np.asarray(z["dummy"]).any()
    frames = list(range(0, len(xyz), a.stride))[: a.frames or None]
    d = {k: [] for k in KEYS}
    if part.exists():
        with np.load(part, allow_pickle=False) as z:
            d = {k: list(z[k]) for k in KEYS}
    leg = eh.local_E.Leg(SYS)
    me = k2.ModelEnergyK2(leg, 0, head=HEAD, backbone=BB, device=a.device)
    meta = {"source": str(SRC / f"rep{a.rep}_S0.npz"), "stride": a.stride, "identity": me.identity,
            "device": a.device, "units": "kJ/mol", "T_K": leg.temperature_K}
    t0 = time.perf_counter()
    for f in frames[len(d["frame"]):]:
        du = me(xyz[f])
        c = me.last_components
        for k, v in (("frame", f), ("dU", du), ("d_atom", c["d_atom"]), ("q", float(c["q"])),
                     ("C_bb", float(c["C_bb"])), ("C_MM", float(np.sum(c["C_MM"])))):
            d[k].append(v)
        n = len(d["frame"])
        if n % 10 == 0:
            save(part, d, meta)
            print(f"rep{a.rep}: {n}/{len(frames)} frames; {(time.perf_counter() - t0) / max(me.calls, 1):.2f} s/frame",
                  flush=True)
    dd = {k: np.asarray(v) for k, v in d.items()}
    meta["closure_max"] = float(np.max(np.abs(dd["d_atom"].sum(1) + dd["q"] - dd["dU"])))
    assert meta["closure_max"] < 1e-8
    save(out, dd, meta)
    part.unlink(missing_ok=True)
    print(f"{out.name}: {len(dd['frame'])} frames; closure {meta['closure_max']:.1e}; "
          f"{(time.perf_counter() - t0) / max(me.calls, 1):.2f} s/frame", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rep", type=int)
    ap.add_argument("device", nargs="?", default="cuda")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--tag", default="")
    main(ap.parse_args())
