#!/usr/bin/env bash
# MLP relabel of every saved MM frame (2 ps spacing) of head_calibration step 2, prep 1-10 (10 x 1000 frames), for the
# one-step reweighting a0 = -RT ln <exp(-b dU_K2)>_MM (user 2026-11-13: MM gives frames, MLP relabels, weights).
# step2_eval.py unchanged (same scoring as the existing stride-5 rows); output mm/prep{p}_S0_r_s1.json. 0 MD.
# 4 processes on one GPU. Resumable: rerun the same command (frames already written are skipped).
set -euo pipefail
cd /home/ruigengji/E3D/experiments/2026-11-07_head_calibration
export P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export TH=${OMP_NUM_THREADS:-8}
LG=/home/ruigengji/E3D/experiments/2026-11-13_next_route/logs
mkdir -p $LG
export LG
fail=0
printf '%s\n' ${PREPS:-1 2 3 4 5 6 7 8 9 10} | xargs -P 4 -I{} sh -c \
  '$P -u step2_eval.py mm/prep{}_S0.npz 1 cuda $TH > $LG/relabel_s1_prep{}.log 2>&1 && echo "ok prep{}" || { echo "FAILED prep{}"; exit 1; }' \
  || fail=1
if (( fail == 0 )); then echo "ALL DONE $(date '+%F %T')"; else echo "INCOMPLETE $(date '+%F %T')"; exit 1; fi
