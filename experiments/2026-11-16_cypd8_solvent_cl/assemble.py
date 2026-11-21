"""CypD-8 solvent leg, design §7.3.1 / §7.5: MM clustering + thermodynamics, atomic split, leg assembly. CPU, 0 model calls.

MM frames: groupwise_mm rep{1..21}_S0.npz (500 frames each, 1 ps, 300 K) -> all 10,500 frames define cluster populations.
MLP: k2atoms_rep*.npz (every 10th frame, 1050 frames; dU = C_bb - C_MM, d_i, q).
Descriptors (MM-computable only): |E|^2 at each ligand heavy atom from all non-ligand point charges within 1.0 nm
(per-atom minimum image), ligand-environment point-charge energy sum_i q_i phi_i (same cutoff), water-O count within
0.35 nm of each ligand N/O, torsions T1 = 14-3-6-16 and T5 = 3-6-16-2 (sin, cos; design §10.2). Standardized, k-means.
a_0^cl = -RT ln sum_c p_c exp(-b <dU>_c);  atomic split by the analytic eta integral over clusters (design §7.5);
f_i = sum_k b_(k,i) - A_i^cl, f_rem = -R^cl; sum dF^V = +61.05 (2026-10-26_mm_bridge, 3 reps).
"""
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SYS = "CyclophilinD_ligand-8"
SRC = Path("/home/ruigengji/E3D/experiments/2026-10-23_groupwise_dummy/runs") / SYS
LEG = Path("/home/ruigengji/E3D/data/solvent_legs_ibs") / SYS / "rep1"
BR = Path("/home/ruigengji/E3D/experiments/2026-10-26_mm_bridge/runs") / SYS
T = 300.0
RT = 0.0083144626 * T
NL, CUT = 35, 1.0
T1, T5 = (14, 3, 6, 16), (3, 6, 16, 2)
DFV = [61.06, 61.11, 60.97]                       # MM chain dF^V per rep (2026-10-26_mm_bridge/RESULT.md)
ETA = np.linspace(0, 1, 2001)


def elements():
    el = []
    for line in open(LEG / "topology_solvent.cif"):
        if line.startswith(("HETATM", "ATOM")):
            el.append(line.split()[2])
            if len(el) == NL:
                return el


def charges():
    import openmm
    s = openmm.XmlSerializer.deserialize(open(LEG / "system_solvent.xml").read())
    nb = [f for f in s.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    return np.array([nb.getParticleParameters(i)[0]._value for i in range(s.getNumParticles())])


EL = elements()
HEAVY = [i for i in range(NL) if EL[i] != "H"]
POLAR = [i for i in range(NL) if EL[i] in ("N", "O")]


def dihedral(x, a, b, c, d):
    b0, b1, b2 = x[a] - x[b], x[c] - x[b], x[d] - x[c]
    b1 /= np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return math.atan2(np.cross(b1, v) @ w, v @ w)


def rep_descriptors(r):
    q = charges()
    env = np.arange(NL, len(q))
    qe = q[env]
    wO = env[np.isclose(qe, -0.834)]
    with np.load(SRC / f"rep{r}_S0.npz", allow_pickle=False) as z:
        xyz, box = np.asarray(z["xyz"], np.float64), np.diag(np.asarray(z["box"], np.float64))
    out = []
    for x in xyz:
        f = []
        eint = 0.0
        for i in HEAVY + [i for i in range(NL) if EL[i] == "H"]:
            d = x[env] - x[i]
            d -= box * np.round(d / box)
            rr = np.linalg.norm(d, axis=1)
            m = rr < CUT
            if i in HEAVY:
                E = (-qe[m, None] * d[m] / rr[m, None] ** 3).sum(0)
                f.append(E @ E)
            eint += q[i] * (qe[m] / rr[m]).sum()
        for i in POLAR:
            d = x[wO] - x[i]
            d -= box * np.round(d / box)
            f.append((np.linalg.norm(d, axis=1) < 0.35).sum())
        for t in (T1, T5):
            a = dihedral(x, *t)
            f += [math.sin(a), math.cos(a)]
        f.append(eint)
        out.append(f)
    return np.array(out)


def a0(du, w):
    du, w = np.asarray(du), np.asarray(w, float)
    m = du.min()
    return float(-RT * math.log((w * np.exp(-(du - m) / RT)).sum() / w.sum()) + m)


def kmeans(X, k, rng, it=100):
    c = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        lab = ((X[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab


def cluster_thermo(D, scored, du, da, q, k, seed):
    """D: descriptors of all frames; scored: indices of scored frames (aligned with du, da, q)."""
    X = (D - D.mean(0)) / D.std(0)
    lab = kmeans(X, k, np.random.default_rng(seed))
    ls = lab[scored]
    ids = [j for j in range(k) if (ls == j).any()]
    pc = np.array([(lab == j).sum() for j in ids], float)
    pc /= pc.sum()
    mu = np.array([du[ls == j].mean() for j in ids])
    mA = np.array([da[ls == j].mean(0) for j in ids])
    mQ = np.array([q[ls == j].mean() for j in ids])
    lw = np.log(pc)[None] - ETA[:, None] * mu[None] / RT
    w = np.exp(lw - lw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    unscored = float(sum((lab == j).sum() for j in range(k) if not (ls == j).any()) / len(lab))
    return a0(mu, pc), np.trapezoid(w @ mA, ETA, axis=0), float(np.trapezoid(w @ mQ, ETA)), unscored


def main():
    cache = HERE / "descriptors.npz"
    if cache.exists():
        D = np.load(cache)["D"]
    else:
        with Pool(8) as p:
            D = np.concatenate(p.map(rep_descriptors, range(1, 22)))
        np.savez(cache, D=D)
    rep = np.repeat(np.arange(1, 22), 500)
    frame = np.tile(np.arange(500), 21)
    du, da, q, idx = [], [], [], []
    for r in range(1, 22):
        z = np.load(HERE / f"k2atoms_rep{r}.npz", allow_pickle=False)
        idx += list((r - 1) * 500 + z["frame"])
        du.append(z["dU"]); da.append(z["d_atom"]); q.append(z["q"])
    du, da, q, idx = np.concatenate(du), np.concatenate(da), np.concatenate(q), np.array(idx)
    out = {"n_frames": len(D), "n_scored": len(idx), "n_descriptors": D.shape[1],
           "mean_dU_scored": float(du.mean()), "sd_dU_scored_RT": float(du.std() / RT),
           "a0_frame_reweighting_scored": a0(du, np.ones(len(du))), "k_scan": {}}
    print(f"frames {len(D)}, scored {len(idx)}, descriptors {D.shape[1]}; <dU> {du.mean():.2f}, sd {du.std() / RT:.2f} RT; "
          f"per-frame reweighting (scored) {out['a0_frame_reweighting_scored']:.2f}")
    for k in (2, 5, 10, 20):
        v = [cluster_thermo(D, idx, du, da, q, k, s) for s in range(10)]
        a = [x[0] for x in v]
        out["k_scan"][k] = {"a0_cl": a, "max_unscored_population": max(x[3] for x in v)}
        print(f"k={k:3d}: a0_cl mean {np.mean(a):.2f}, range {min(a):.2f} .. {max(a):.2f}; "
              f"max population in clusters with no scored frame {max(x[3] for x in v):.3f}")
    K = 10
    runs = [cluster_thermo(D, idx, du, da, q, K, s) for s in range(10)]
    a = float(np.mean([x[0] for x in runs])); A = np.mean([x[1] for x in runs], 0); R = float(np.mean([x[2] for x in runs]))
    closure = max(abs(x[1].sum() + x[2] - x[0]) for x in runs)
    rng = np.random.default_rng(2026)
    bsa, bsA, bsR = [], [], []
    for _ in range(200):
        pick = rng.integers(1, 22, size=21)
        allf = np.concatenate([np.flatnonzero(rep == r) for r in pick])
        pos = {}
        sc_new, sc_old = [], []
        for n_, r in enumerate(pick):
            for j in np.flatnonzero((idx // 500) == r - 1):
                sc_new.append(n_ * 500 + idx[j] % 500)
                sc_old.append(j)
        a_, A_, R_, _ = cluster_thermo(D[allf], np.array(sc_new), du[sc_old], da[sc_old], q[sc_old], K, 0)
        bsa.append(a_); bsA.append(A_); bsR.append(R_)
    # MM stability (descriptive): populations of the k=10 clusters, first vs second half of each rep
    X = (D - D.mean(0)) / D.std(0)
    lab = kmeans(X, K, np.random.default_rng(0))
    p1 = np.bincount(lab[frame < 250], minlength=K) / (frame < 250).sum()
    p2 = np.bincount(lab[frame >= 250], minlength=K) / (frame >= 250).sum()
    # MM path terms
    b = np.zeros((3, NL))
    for r in (1, 2, 3):
        for g in (1, 2, 3, 4):
            j = json.load(open(BR / f"rep{r}/atom_deriv_G{g}.json"))
            for at, v in zip(j["atoms"], j["b_atom"]):
                b[r - 1, at] += v
    bm, bs = b.mean(0), b.std(0, ddof=1)
    f = bm - A
    dfv = float(np.mean(DFV))
    out.update({"k": K, "a0_cl": a, "a0_cl_bootstrap_sd": float(np.std(bsa)), "R_cl": R, "R_cl_sd": float(np.std(bsR)),
                "A_cl": A.tolist(), "A_cl_sd": np.std(bsA, 0).tolist(), "closure_max": closure,
                "b_mean": bm.tolist(), "b_sd": bs.tolist(), "f_i": f.tolist(), "f_rem": -R, "elements": EL,
                "sum_dFV": dfv, "dF_dec_K2": dfv - a, "sum_f_plus_rem": float(f.sum() - R),
                "eps_total": float(dfv - a - (f.sum() - R)),
                "populations_first_half": p1.tolist(), "populations_second_half": p2.tolist()})
    print(f"k={K}: a0_cl {a:.2f} (rep bootstrap sd {np.std(bsa):.2f}); R_cl {R:+.2f} (sd {np.std(bsR):.2f}); "
          f"sum A {A.sum():+.2f}; closure {closure:.1e}")
    print(f"dF_dec^K2 = {dfv:.2f} - ({a:.2f}) = {dfv - a:+.2f};  sum f_i {f.sum():+.2f}, f_rem {-R:+.2f}, "
          f"sum f + f_rem {f.sum() - R:+.2f}, eps_total {dfv - a - (f.sum() - R):+.2f}")
    print("populations k=10 first half :", np.round(p1, 3).tolist())
    print("populations k=10 second half:", np.round(p2, 3).tolist())
    print("atom el   sum_b (sd)        A_cl (sd)        f_i")
    for i in range(NL):
        print(f"{i:3d}  {EL[i]:2s} {bm[i]:+8.2f} ({bs[i]:.2f})  {A[i]:+8.2f} ({np.std(bsA, 0)[i]:.2f})  {f[i]:+8.2f}")
    (HERE / "assemble.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
