"""Late eta=1 snapshots from the four B2x ladders (sweep 2000 save, the walker holding the eta=1 label), written as
start frames for k2_chain.py (xyz[i] = prep i+1). Read only; no model, no MD."""
import json
import sys
from pathlib import Path

import numpy as np

ETA = Path("/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc")
sys.path.insert(0, str(ETA))
import k2_exchange as kx  # noqa: E402

HERE = Path(__file__).resolve().parent
xyz, rows, ident = [], [], None
for p in (1, 2, 3, 4):
    m, z = kx.read_ladder(ETA / f"runs/acetamide/k2ladder_S0_prep{p}_pilotB2x2000.npz")
    k1 = len(m["etas"]) - 1
    assert float(m["etas"][k1]) == 1.0
    me = {k: m[k] for k in ("head", "backbone", "T_K")}
    assert ident is None or ident == me
    ident = me
    xs, perm = np.asarray(z["xyz_sweeps"]), np.asarray(z["perm"])
    i = int(np.argmax(xs))
    s = int(xs[i])
    w = int(perm[s - 1, k1])
    assert float(z["label_dU"][s - 1, k1]) == float(z["dU"][s - 1, w])   # walker w holds the eta=1 label after sweep s
    xyz.append(np.asarray(z["xyz"][i, w], np.float64))
    rows.append({"prep": p, "sweep": s, "walker": w, "recorded_dU_K2": float(z["dU"][s - 1, w]),
                 "eta1_label_mean_dU_1501_2000": float(np.asarray(z["label_dU"])[1500:2000, k1].mean())})
    print(rows[-1], flush=True)
out = HERE / "snapshots_B2x_eta1_s2000.npz"
np.savez(out, xyz=np.asarray(xyz), meta=json.dumps({"source": "k2ladder_S0_prep{1..4}_pilotB2x2000.npz",
                                                     "frames": rows, **ident}))
print(out, ident)
