"""CypD-8 complex S0 research trial, PLAN.md steps 2-3: provisional Omega with protein residues, K2 dU = C_bb - C_MM.

Omega(x) (trial rule, not frozen): ligand + every protein residue with any atom within RADIUS nm of any ligand atom
(whole residues, minimum image) + the 50 waters whose O is nearest any ligand atom; ions excluded (as solvent legs).
Residues are imaged onto the ligand centroid. Each peptide bond from a selected residue to an unselected protein
residue is capped with H on the selected atom (C-H 1.09, N-H 1.01 A along the bond); caps enter the ML clusters only.
Omega total charge = sum of MM charges of the selected residues (integer; checked) and is passed to POLAR:
    C_bb = E_bb(L+Omega; q) - E_bb(L; 0) - E_bb(Omega; q)        (frozen MACE-POLAR-1-M, float64)
    C_MM = sum over ligand x Omega real atoms of Coulomb (plain 1/r) + LJ (cutoff), as local_E.Leg.c_mm
No head readout in the trial. 0 MD.

python score_complex.py REP [DEVICE] [--src-tag T] [--stride 10] [--radius 0.5] [--frames N] [--tag T]
Output: score_rep<R>_r<RADIUS><tag>.npz next to this script (partial every 10 frames; rerun resumes).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import openmm
import torch
from openmm import app, unit

sys.path.insert(0, "/home/ruigengji/E3D")
from decomp.data import mace_batch  # noqa: E402

HERE = Path(__file__).resolve().parent
INP = Path("/home/ruigengji/E3D/data/complex_legs_ibs/CyclophilinD_ligand-8")
BB = "/home/ruigengji/MLP/mace/MACE-POLAR-1-M.model"
EV = 96.485332
K_E = 138.935458          # OpenMM Coulomb constant, kJ/mol nm e^-2
N_WATER = 50
NONPROT = {"HOH", "NA", "CL", "LIG"}
CAP = {"C": 1.09, "N": 1.01, "S": 1.34}


class ComplexOmega:
    def __init__(self, rep):
        top = app.PDBxFile(str(INP / f"rep{rep}/topology.cif")).topology
        atoms = list(top.atoms())
        self.lig = np.array(json.load(open(INP / f"rep{rep}/ligand_indices.json"))["ligand_indices"])
        self.num = np.array([a.element.atomic_number for a in atoms])
        self.el = [a.element.symbol for a in atoms]
        res = [a.residue for a in atoms]
        self.resindex = np.array([r.index for r in res])
        self.resname = np.array([r.name for r in res])
        self.reslabel = {r.index: f"{r.name}{r.id}" for r in top.residues()}
        prot = ~np.isin(self.resname, list(NONPROT))
        self.prot_atoms = np.flatnonzero(prot)
        self.water_O = np.flatnonzero((self.resname == "HOH") & (self.num == 8))
        self.res_atoms = {}
        for i in np.flatnonzero(prot | (self.resname == "HOH")):
            self.res_atoms.setdefault(int(self.resindex[i]), []).append(int(i))
        self.peptide = [(a.index, b.index) for a, b in top.bonds()
                        if a.residue.index != b.residue.index and prot[a.index] and prot[b.index]]
        s = openmm.XmlSerializer.deserialize((INP / "system_native.xml").read_text())
        nb = [f for f in s.getForces() if isinstance(f, openmm.NonbondedForce)][0]
        p = [nb.getParticleParameters(i) for i in range(s.getNumParticles())]
        self.q = np.array([x[0].value_in_unit(unit.elementary_charge) for x in p])
        self.sig = np.array([x[1].value_in_unit(unit.nanometer) for x in p])
        self.eps = np.array([x[2].value_in_unit(unit.kilojoule_per_mole) for x in p])
        self.rc = nb.getCutoffDistance().value_in_unit(unit.nanometer)
        assert abs(self.q[self.lig].sum()) < 1e-6

    def carve(self, x, box, radius):
        """x [n,3] nm; returns dict with ML arrays (A), MM real-atom indices / positions (nm) and bookkeeping."""
        L = self.lig
        cL = x[L].mean(0)

        def mind(idx):
            d = x[idx][:, None] - x[L][None]
            d -= box * np.round(d / box)
            return np.linalg.norm(d, axis=-1).min(1)
        dp = mind(self.prot_atoms)
        sel_res = sorted({int(self.resindex[i]) for i in self.prot_atoms[dp < radius]})
        dw = mind(self.water_O)
        wat_res = [int(self.resindex[i]) for i in self.water_O[np.argsort(dw)[:N_WATER]]]
        real, pos = [], []
        shift_of = {}
        for r in sel_res + wat_res:
            idx = self.res_atoms[r]
            sh = box * np.round((x[idx[0]] - cL) / box)
            shift_of[r] = sh
            real += idx
            pos.append(x[idx] - sh)
        real = np.array(real)
        pos = np.concatenate(pos)
        caps = []
        selset = set(sel_res)
        for a, b in self.peptide:
            ra, rb = int(self.resindex[a]), int(self.resindex[b])
            for i, j, ri, rj in ((a, b, ra, rb), (b, a, rb, ra)):
                if ri in selset and rj not in selset:
                    xi = x[i] - shift_of[ri]
                    xj = x[j] - box * np.round((x[j] - x[i]) / box) - shift_of[ri]
                    u = (xj - xi) / np.linalg.norm(xj - xi)
                    caps.append(xi + u * CAP[self.el[i]] / 10.0)
        qtot = float(self.q[real].sum())
        if abs(qtot - round(qtot)) > 1e-3:
            raise ValueError(f"Omega charge {qtot} is not an integer")
        lig_pos = x[L]
        ml_pos = np.concatenate([lig_pos, pos] + ([np.array(caps)] if caps else [])) * 10.0
        ml_num = np.concatenate([self.num[L], self.num[real], np.ones(len(caps), int)])
        frag = np.r_[np.zeros(len(L), int), np.ones(len(real) + len(caps), int)]
        return {"ml_pos": ml_pos, "ml_num": ml_num, "frag": frag, "q": int(round(qtot)), "real": real,
                "pos_real_nm": pos, "lig_nm": lig_pos, "residues": [self.reslabel[r] for r in sel_res],
                "waters": wat_res, "n_caps": len(caps)}

    def c_mm(self, cl):
        L, W = self.lig, cl["real"]
        r = np.linalg.norm(cl["lig_nm"][:, None] - cl["pos_real_nm"][None], axis=-1)
        coul = K_E * self.q[L][:, None] * self.q[W][None] / r
        sig = 0.5 * (self.sig[L][:, None] + self.sig[W][None])
        eps = np.sqrt(self.eps[L][:, None] * self.eps[W][None])
        sr6 = (sig / r) ** 6
        lj = np.where(r < self.rc, 4 * eps * (sr6 * sr6 - sr6), 0.0)
        return float(coul.sum()), float(lj.sum())


def c_bb(bb, cl, device):
    def E(p, z, q):
        b = mace_batch([p], [z], bb, charges=[q], device=device, dtype=torch.float64)
        return float(bb(b, training=False, compute_force=False)["energy"].detach()[0])
    f = cl["frag"]
    whole = E(cl["ml_pos"], cl["ml_num"], cl["q"])
    a = E(cl["ml_pos"][f == 0], cl["ml_num"][f == 0], 0)
    b = E(cl["ml_pos"][f == 1], cl["ml_num"][f == 1], cl["q"])
    return (whole - a - b) * EV


def main(a):
    src = HERE / f"md_rep{a.rep}{a.src_tag}"
    out = HERE / f"score_rep{a.rep}_r{a.radius:g}{a.tag}.npz"
    part = out.with_name(out.stem + ".partial.npz")
    if out.exists():
        print(f"{out.name}: complete, skipped")
        return
    chunks = sorted(p for p in src.glob("chunk_*.npz") if not p.name.endswith(".tmp.npz"))
    xyz = np.concatenate([np.load(p)["xyz"] for p in chunks]).astype(np.float64)
    box = np.load(chunks[0])["box_nm"]
    box = np.diag(box) if box.ndim == 2 else box
    frames = list(range(0, len(xyz), a.stride))[: a.frames or None]
    om = ComplexOmega(a.rep)
    bb = torch.load(BB, map_location="cpu", weights_only=False).to(torch.float64).to(a.device).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    keys = ("frame", "dU", "C_bb", "C_MM_coul", "C_MM_lj", "q", "n_ml_atoms", "n_res", "n_caps")
    d = {k: [] for k in keys}
    res_lists = []
    if part.exists():
        with np.load(part, allow_pickle=False) as z:
            d = {k: list(z[k]) for k in keys}
            res_lists = json.loads(str(z["residues"]))
    t0 = time.perf_counter()
    for f in frames[len(d["frame"]):]:
        cl = om.carve(xyz[f], box, a.radius)
        cb = c_bb(bb, cl, a.device)
        co, lj = om.c_mm(cl)
        for k, v in (("frame", f), ("dU", cb - co - lj), ("C_bb", cb), ("C_MM_coul", co), ("C_MM_lj", lj), ("q", cl["q"]),
                     ("n_ml_atoms", len(cl["ml_num"])), ("n_res", len(cl["residues"])), ("n_caps", cl["n_caps"])):
            d[k].append(v)
        res_lists.append(cl["residues"])
        n = len(d["frame"])
        if n % 10 == 0 or n == len(frames):
            tmp = part.with_suffix(".tmp.npz")
            np.savez(tmp, **{k: np.asarray(v) for k, v in d.items()}, residues=json.dumps(res_lists))
            tmp.replace(part)
            print(f"rep{a.rep} r={a.radius:g}: {n}/{len(frames)}; last dU {d['dU'][-1]:.2f} (C_bb {cb:.1f}, C_MM {co + lj:.1f}), "
                  f"q {cl['q']}, {len(cl['ml_num'])} ML atoms, {cl['n_caps']} caps; "
                  f"{(time.perf_counter() - t0) / n:.2f} s/frame", flush=True)
    meta = {"source": str(src), "stride": a.stride, "radius_nm": a.radius, "n_water": N_WATER, "backbone": BB,
            "device": a.device, "units": "kJ/mol", "rule": "trial Omega, see docstring"}
    np.savez(out, **{k: np.asarray(v) for k, v in d.items()}, residues=json.dumps(res_lists), meta=json.dumps(meta))
    part.unlink(missing_ok=True)
    print(f"{out.name}: {len(d['frame'])} frames", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rep", type=int)
    ap.add_argument("device", nargs="?", default="cuda")
    ap.add_argument("--src-tag", default="")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--tag", default="")
    main(ap.parse_args())
