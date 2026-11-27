"""CypD-8 complex S0 MM MD for the research trial (PLAN.md step 1). No Boresch restraint (trial only, see PLAN.md).

System: data/complex_legs_ibs/CyclophilinD_ligand-8/system_native.xml; start: rep<R>/pre_equil_final_state.npz (IBS).
Langevin middle 300 K, 1/ps, 2 fs, fixed box; EQUIL_PS equilibration, then PROD_PS with a full-box frame every
FRAME_PS (float32 nm), written in chunks of 50 frames. Resumable: rerun the same command (finished chunks kept; the
run continues from the last chunk's checkpoint, or its positions / velocities if the checkpoint does not load).

python md_S0.py REP [--equil-ps 100] [--prod-ps 1000] [--frame-ps 2] [--tag T] [--platform CUDA]
Output: md_rep<R><tag>/ (equil.npz, chunk_000.npz ...), meta in each file.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import openmm
from openmm import unit

HERE = Path(__file__).resolve().parent
INP = Path("/home/ruigengji/E3D/data/complex_legs_ibs/CyclophilinD_ligand-8")
T_K, DT_PS, FRIC, CHUNK = 300.0, 0.002, 1.0, 50


def state_arrays(c):
    st = c.getState(getPositions=True, getVelocities=True, getEnergy=True)
    return (st.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
            st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))


def save(path, **kw):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **kw)
    tmp.replace(path)


def restore(c, z):
    try:
        c.loadCheckpoint(z["checkpoint"].tobytes())
        return "checkpoint"
    except Exception as err:
        c.setPositions(z["last_positions"])
        c.setVelocities(z["last_velocities"])
        return f"positions/velocities ({type(err).__name__})"


def main(a):
    out = HERE / f"md_rep{a.rep}{a.tag}"
    out.mkdir(exist_ok=True)
    system = openmm.XmlSerializer.deserialize((INP / "system_native.xml").read_text())
    with np.load(INP / f"rep{a.rep}/pre_equil_final_state.npz", allow_pickle=False) as z:
        pos0, box = np.asarray(z["positions_nm"], np.float64), np.asarray(z["box_nm"], np.float64)
    seed = 7000 + a.rep
    ig = openmm.LangevinMiddleIntegrator(T_K * unit.kelvin, FRIC / unit.picosecond, DT_PS * unit.picosecond)
    ig.setRandomNumberSeed(seed)
    plat = openmm.Platform.getPlatformByName(a.platform)
    props = {"Precision": "mixed"} if a.platform == "CUDA" else {}
    c = openmm.Context(system, ig, plat, props)
    c.setPeriodicBoxVectors(*[openmm.Vec3(*v) for v in (np.diag(box) if box.ndim == 1 else box)])
    meta = {"rep": a.rep, "T_K": T_K, "dt_ps": DT_PS, "friction_per_ps": FRIC, "equil_ps": a.equil_ps,
            "prod_ps": a.prod_ps, "frame_ps": a.frame_ps, "seed": seed, "restraint": "none (trial)",
            "system": str(INP / "system_native.xml"), "start": str(INP / f"rep{a.rep}/pre_equil_final_state.npz"),
            "platform": a.platform}
    n_fr = int(round(a.frame_ps / DT_PS))
    n_frames = int(round(a.prod_ps / a.frame_ps))
    n_chunks = -(-n_frames // CHUNK)
    eq = out / "equil.npz"
    done = sorted(out.glob("chunk_*.npz"))
    done = [p for p in done if not p.name.endswith(".tmp.npz")]
    if done:
        with np.load(done[-1], allow_pickle=False) as z:
            if json.loads(str(z["meta"]))["run"] != meta:
                raise SystemExit(f"{done[-1]}: settings differ; use another --tag")
            print(f"resume after {done[-1].name} from {restore(c, z)}", flush=True)
    elif eq.exists():
        with np.load(eq, allow_pickle=False) as z:
            if json.loads(str(z["meta"]))["run"] != meta:
                raise SystemExit(f"{eq}: settings differ; use another --tag")
            print(f"equilibration done; continuing from {restore(c, z)}", flush=True)
    else:
        c.setPositions(pos0)
        c.setVelocitiesToTemperature(T_K * unit.kelvin, seed)
        t = time.perf_counter()
        ig.step(int(round(a.equil_ps / DT_PS)))
        p, v, e = state_arrays(c)
        save(eq, last_positions=p, last_velocities=v, checkpoint=np.frombuffer(c.createCheckpoint(), np.uint8),
             meta=json.dumps({"run": meta, "V_kJmol": e, "seconds": time.perf_counter() - t}))
        dt = time.perf_counter() - t
        print(f"equil {a.equil_ps:g} ps in {dt:.0f} s ({a.equil_ps / 1000 / (dt / 86400):.0f} ns/day); V {e:.1f}", flush=True)
    for k in range(len(done), n_chunks):
        m = min(CHUNK, n_frames - k * CHUNK)
        xyz = np.zeros((m, system.getNumParticles(), 3), np.float32)
        V, times = np.zeros(m), np.zeros(m)
        t = time.perf_counter()
        for i in range(m):
            ig.step(n_fr)
            st = c.getState(getPositions=True, getEnergy=True)
            xyz[i] = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            V[i] = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            times[i] = st.getTime().value_in_unit(unit.picosecond)
        p, v, _ = state_arrays(c)
        save(out / f"chunk_{k:03d}.npz", xyz=xyz, V=V, time_ps=times, box_nm=box, last_positions=p, last_velocities=v,
             checkpoint=np.frombuffer(c.createCheckpoint(), np.uint8),
             meta=json.dumps({"run": meta, "chunk": k, "first_frame": k * CHUNK}))
        dt = time.perf_counter() - t
        print(f"chunk {k + 1}/{n_chunks}: {m} frames in {dt:.0f} s ({m * a.frame_ps / 1000 / (dt / 86400):.0f} ns/day); "
              f"V {V.mean():.1f}", flush=True)
    print(f"rep{a.rep}{a.tag}: {n_chunks} chunks done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rep", type=int)
    ap.add_argument("--equil-ps", type=float, default=100.0)
    ap.add_argument("--prod-ps", type=float, default=1000.0)
    ap.add_argument("--frame-ps", type=float, default=2.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--platform", default="CUDA")
    main(ap.parse_args())
