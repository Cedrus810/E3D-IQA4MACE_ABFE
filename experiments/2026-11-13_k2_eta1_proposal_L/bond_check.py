"""Read-only: does the proposal ddU = dU(prop) - dU(current) of the eta=1 L-control chains follow the ligand's fast
bond lengths? acetamide atoms: 1 = carbonyl C, 2 = N, 3 = O. Linear fit ddU ~ a*dC=O + b*dC-N + c over all proposals."""
import numpy as np
R = "/home/ruigengji/E3D/experiments/2026-10-25_eta_hmc/runs/acetamide"


def bl(x, i, j):
    return np.linalg.norm(x[..., i, :] - x[..., j, :], axis=-1) * 10          # Angstrom


for L in (20, 5):
    allr = []
    for p in (1, 2, 3, 4):
        z = np.load(f"{R}/k2chain_S0_eta1.000_B2xp{p}s2000_Lcmp_L{L}.npz", allow_pickle=False)
        du = z["dU"]
        pdu = z["prop_C_bb"] - z["prop_C_MM"].reshape(len(du), -1).sum(1)
        dd = (pdu - np.r_[np.nan, du[:-1]])[1:]
        lx, px = z["lig_xyz"], z["prop_lig_xyz"]
        cco, pco, ccn, pcn = bl(lx, 1, 3), bl(px, 1, 3), bl(lx, 1, 2), bl(px, 1, 2)
        dco, dcn = (pco - np.r_[np.nan, cco[:-1]])[1:], (pcn - np.r_[np.nan, ccn[:-1]])[1:]
        print(f"L{L} p{p}: current C=O {cco.mean():.3f} C-N {ccn.mean():.3f} | proposal C=O {pco.mean():.3f}+-{pco.std():.3f}"
              f" C-N {pcn.mean():.3f}+-{pcn.std():.3f} | corr(ddU,dC=O) {np.corrcoef(dd, dco)[0, 1]:+.2f}"
              f" corr(ddU,dC-N) {np.corrcoef(dd, dcn)[0, 1]:+.2f}")
        allr.append((dd, dco, dcn))
    dd = np.concatenate([a[0] for a in allr])
    X = np.c_[np.concatenate([a[1] for a in allr]), np.concatenate([a[2] for a in allr]), np.ones(len(dd))]
    coef = np.linalg.lstsq(X, dd, rcond=None)[0]
    pred = X @ coef
    print(f"L{L} pooled: ddU ~ {coef[0]:.1f}*dC=O + {coef[1]:.1f}*dC-N + {coef[2]:.1f} (kJ/mol, A); "
          f"R^2 {1 - ((dd - pred) ** 2).sum() / ((dd - dd.mean()) ** 2).sum():.2f}")
