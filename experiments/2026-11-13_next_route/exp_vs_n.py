"""Read-only: one-step reweighting a0 = -RT ln <exp(-b dU_K2)>_MM on the 2000 MM frames (head_calibration step 2) as a
function of the number of frames (preps added in order 1..10), with Kish ESS and the weight of the largest frame."""
import json
import math
from pathlib import Path

HC = Path("/home/ruigengji/E3D/experiments/2026-11-07_head_calibration/mm")
RT = 0.0083144626 * 298.15
x = []
for p in range(1, 11):
    x += [r["bb_minus_MM"] for r in json.load(open(HC / f"prep{p}_S0_r_s5.json"))["rows"]]
    m = min(x)
    w = [math.exp(-(v - m) / RT) for v in x]
    s = sum(w)
    print(f"N={len(x):5d}: a0_EXP {-RT * math.log(s / len(x)) + m:7.2f} kJ/mol  ESS {s * s / sum(v * v for v in w):5.1f}  "
          f"max weight {max(w) / s:.2f}  min dU {m:6.1f}")
