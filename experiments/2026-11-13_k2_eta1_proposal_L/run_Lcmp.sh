#!/usr/bin/env bash
# K2 eta=1 proposal-length control on acetamide S0: L=20 (40 fs, current) vs L=5 (10 fs) MM-HMC, model-energy
# Metropolis unchanged (k2_chain.py). Starts: 4 late eta=1 snapshots from the B2x ladders (snapshots_B2x_eta1_s2000.npz,
# frame i = prep i+1). 200 cycles per chain, 8 chains, 1608 K2 queries. Same start label -> same seeds for L=20 / L=5
# (paired). Whole-box coordinates every cycle, rejected repeats kept. One process per snapshot (L=20 then L=5).
# Resumable: rerun the same command (k2_chain resumes / skips complete chains).
set -euo pipefail
HERE=/home/ruigengji/E3D/experiments/2026-11-13_k2_eta1_proposal_L
cd /home/ruigengji/E3D/experiments/2026-10-25_eta_hmc
export P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export HEAD=/home/ruigengji/E3D/runs/polar-M/ckpt/joint_organic_n50000_c10000_lampool400_solvent_es_resp_v2_h256_s104000_nvar_N.pt
export BB=/home/ruigengji/MLP/mace/MACE-POLAR-1-M.model
export SNAP=$HERE/snapshots_B2x_eta1_s2000.npz LG=$HERE/logs CYC=${CYC:-200} TAGX=${TAGX:-}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONDONTWRITEBYTECODE=1
mkdir -p $LG
fail=0
printf '%s\n' ${PREPS:-1 2 3 4} | xargs -P 4 -I{} sh -c '
  for L in 20 5; do
    $P -u k2_chain.py acetamide --eta 1.0 --start-file $SNAP --start-frame $(({} - 1)) --start-label B2xp{}s2000 \
      --head $HEAD --backbone $BB --L $L --cycles $CYC --checkpoint-every 50 --coords-every 1 --tag _Lcmp_L$L$TAGX \
      > $LG/p{}_L$L$TAGX.log 2>&1 || { echo "FAILED prep={} L=$L"; exit 1; }
    echo "ok prep={} L=$L"
  done' || fail=1
if (( fail == 0 )); then echo "ALL DONE $(date '+%F %T')"; else echo "INCOMPLETE $(date '+%F %T')"; exit 1; fi
