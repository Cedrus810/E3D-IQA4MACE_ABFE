# E3D-IQA4MACE · ABFE

> Current design: [group-wise dummy states, MM sampling, model energies](DESIGN_2026-10-23_groupwise_dummy.md). Every state is sampled by **pure MM MD** — the model never provides MD forces and never participates in accept/reject; it scores ligand–environment coupling energies (at class averages, not frame by frame) and their per-atom decomposition at the report endpoints.
> Read the principle below first, then [HANDOFF_2026-10-28.md](HANDOFF_2026-10-28.md). Links in "Status" and "Layout" to RESEARCH_PLAN / STATUS / PROJECT_PLAN are historical; those files are now in Archive.

English | [中文](README_zh.md) | [日本語](README_ja.md)

**Atom-resolved binding free energies from a physically gauged equivariant
potential — one calculation, every atom accounted for.**

Most equivariant MLIPs write `E = Σᵢ Eᵢ`, and because message passing mixes
everything into each node, an atom's `Eᵢ` has no unique split into
intramolecular, electrostatic and polarization parts. Scale a ligand atom's
`Eᵢ` by λ and you have not removed its interaction with the environment —
you have removed an arbitrary mixture of it and the ligand's own internal
energy, differently for each atom.

This project makes the removal exact:

```
E = Σᵢ E_intra(i) + Σ_{i<j} D_ij          (decomposition, pinned to observables)
D_LE = Σ_{i∈L} Σ_{a∈E} D_ia                (ligand–environment coupling)
```

With the decomposition **constrained by physical observables**, atomic free-energy
contributions can be defined along a specified alchemical path. Their sum equals
the total in the exact-ensemble and exact-integration limit; the attribution still
depends on the path convention. The current groupwise route reports a step-by-atom
matrix under [DESIGN §7.5](DESIGN_2026-10-23_groupwise_dummy.md#75-原子分解误差与输出边界),
with removal-step totals separate from totals grouped by atom membership.
Molecular atomic attribution has not yet been validated.

| | per-atom dG | QM accuracy | polarization / charge transfer |
|---|---|---|---|
| MM-GBSA per-residue | yes (unreliable) | no | no |
| MM ABFE per-group decoupling | yes | no | no |
| plain `Σᵢ Eᵢ` MLIP | no | yes | yes |
| **this work** | **yes** | **yes** | **yes** |

## Status — work in progress

### Current route (2026-11-15 decision): MM clustering + thermodynamics

The ligand is turned dummy **group by group** in a fixed order; every new state is
re-equilibrated and sampled by MM MD (water and environment relax naturally).
Neighbouring endpoints are bridged by MM decharge/softcore-LJ windows (BAR gives
ΔF^V). The model enters only as the endpoint correction:

- **Endpoint correction a_j (§7.3.1)**: the MM production frames of endpoint j are
  clustered (k-means over MM-computable descriptors); the MLP scores only a few
  frames per class, `a_j^cl = −RT ln Σ_c p_c exp(−β⟨δU_j⟩_c)` with class
  populations p_c from MM sampling. The MLP never fits or filters frames —
  "you can never fit the MLP frame by frame".
- **Atomic attribution (§7.5)**: `A_(j,i)^cl` and `R_j^cl` are **analytic η
  integrals at the class level** (`p_c(η) ∝ p_c·exp(−βη⟨δU_j⟩_c)`); they close
  exactly: `Σ_i A_(j,i)^cl + R_j^cl = a_j^cl`. No η sampling anywhere.
- **K2 target identity (2026-11-07)**: the frozen backbone's coupling decides the
  total (`δU = C_bb − C_MM`); the learned head is the atomic readout, with
  `q = C_bb − Σᵢ cH_i` as one reported column. The four-state contract closes to
  6.0e−9 kJ/mol.

**First solvent-leg result (2026-11-15, acetamide):**
`ΔF_dec^K2 = ΣΔF^V − a_0^cl = +46.74 ± 0.59 kJ/mol` (k = 10 classes; the k = 2–20
sweep gives 46.30–46.98; the uncertainty combines the three MM repeats' SD 0.49 and
a prep-level re-clustering bootstrap 0.34). Corresponding hydration free energy
−46.7 kJ/mol, against pure MM −34.13 and literature experiment ≈ −39.9 to −40.6
(literature values, not yet verified against the original entries). The
frame-weighted alternative (−30.08) and the class-average (−11.56) are reported
side by side by design, not hidden as an error. Per-atom decomposition landed in
the same batch (`experiments/2026-11-15_acetamide_solvent_cl/`). The complex leg
starts only after the solvent leg is accepted.

### η-HMC: retired, kept as honest history

The earlier η-HMC line with the K2 head (pilots A / B1 / B2 on acetamide, 11 η ×
4 starts, up to 2000 sweeps) never converged: start-to-start spread of a_0^K2
6.3–8.2 kJ/mol, and at η = 1 the estimate was still drifting at 2000 sweeps. The
drift was diagnosed as real physics — water rearranges around the decoupling
ligand and POLAR's induced polarization responds ~2.6× more than MM's, so the
MM proposals were too slow for the model-shifted ensemble. That diagnosis, not a
model error, motivated the clustering redesign above. Full records:
`experiments/2026-11-08_k2_eta_acetamide/`, decision in
[DESIGN §7.3.1](DESIGN_2026-10-23_groupwise_dummy.md).

### Measured foundations (WP-era record)

- **Negative control reproduces** (WP1): without IQA supervision the node/edge
  split does not converge to IQA on its own — 28× off on synthetic labels, 49×
  on a frozen `mace-omol-0` backbone; with supervision it reorganises at almost
  unchanged E/F accuracy.
- **`L_int` pins the pair sum** (WP3): `Σ D_AB` matches CCSD(T)/CBS interaction
  energies to **0.27 kcal/mol** on 228 held-out DES370K systems.
- **Endpoints exact** (WP6): λ must mask the *graph*, not just edge energies;
  graph masking passes all six consistency tests.
- **Order-independent attribution** (WP7): the diagonal path agrees with
  exhaustive Monte-Carlo Shapley to **0.82%** of the total.
- **SAPT component supervision**: closes 85% of the gap to an edge-by-edge
  oracle, 84–94% on real SAPT data; operating point `sapt+total`.
- **The alchemical Hamiltonian runs under OpenMM** (WP8): via
  `openmm.PythonForce`; endpoint identity survives the bridge to 1.2e-7 eV.
- **Head calibration on real MM frames** (11-07): r = −16.44 ± 0.11 kJ/mol over
  10 independent 2 ns preps; a constant shift takes the held-out RMSE from 17.70
  to 6.71 kJ/mol — level and response errors are separately tracked.

**Not yet done:** acceptance of the solvent-leg number (cluster-count policy,
independent-verification runs), the complex leg and the full binding cycle, and
real IQA labels — every node-gauge result to date uses a synthetic teacher, so
they show that *a* gauge can be imposed on frozen features, not that the *IQA*
gauge lives there.

## Repository layout

```
decomp/                 the package
  head.py               backbone-agnostic decomposition head (E_intra per node, D_ij per edge)
  mace_adapter.py       attach the head to a frozen MACE backbone (WP4)
  lambda_mask.py        atom-wise alchemical coupling — "edge" / "graph" / "anchored"
  polar_es.py           explicit ligand–environment Coulomb channel from MACE-POLAR-1
  losses.py             mixed supervision: E, F, IQA gauge, L_int, SAPT
  train.py              training step for the defining experiment
  data.py               DES370K dimer batches
  fe.py                 TI along the diagonal path, MBAR
  sampling.py           Langevin sampling on the alchemical Hamiltonian
  openmm_bridge.py      run the learned Hamiltonian inside OpenMM; carve an ML region
  hremd.py              replica exchange over lambda
  clusters.py           solvent clusters labelled by the frozen backbone

test_*.py               one experiment per file (measurement record in Archive/ RESEARCH_PLAN_v2 §13)
test_anchored.py        exact checks of the anchored Hamiltonian
run_polar.sh            MACE-POLAR-1 training (one output directory per backbone)
em_system.py            MM-minimise a prepared ABFE leg
prepare_data.py         one-time DES370K → train/val/test splits (by system, not by row)
run_queue.sh            cluster queue for the experiment sequence
DESIGN_2026-10-23_groupwise_dummy.md   the single current design document
MODEL_DEFINITION_from_v3.md            backbone (MACE-POLAR-1-M, frozen) + head + training recipe
HANDOFF_2026-10-28.md                  current-state entry (updated 2026-11-11)
experiments/            dated experiment directories (scripts, logs, results)
Archive/                retired v1/v2/v3 plans, old STATUS, POLAR-shell — do not touch
```

## Reproduce

Environment: `e3nn`, `torch`, `mace-torch`, `pymbar`, `openmm`.
(dev env: miniforge `openmm_dev`, e3nn 0.4.4 — downgraded for MACE-POLAR-1 — /
torch 2.12.0 / mace-torch 0.3.16)

```bash
# 1. Download DES370K from DESRES (https://www.deshawresearch.com/downloads/)
#    and place DES370K.csv in the repo root.
# 2. Build element/charge-filtered splits (hcno, organic, full):
python prepare_data.py

# 3. Run the experiment sequence (negative control, gauge, endpoints,
#    attribution, joint arms A–D):
./run_queue.sh            # or run individual test_*.py
```

Each `test_*.py` writes a JSON record under `logs/` and a head checkpoint
under `ckpt/` (both gitignored); the WP-era numbers quoted above are cited in
the archived RESEARCH_PLAN_v2 §13.

## References

- Shimamura & Nomura, *E3D-IQA* — arXiv:2609.00674 (the defining experiment:
  IQA supervision reorganises the node/edge split of an equivariant potential).
- DES370K: Merchant et al., a def2-TZVPD DFT dataset of 370k counterpoise-corrected
  CCSD(T)/CBS dimer interaction energies (D. E. Shaw Research).
- MACE: Batatia et al.; `mace-omol-0` backbone from the OMol25 model zoo.
