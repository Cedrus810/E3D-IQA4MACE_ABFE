#!/usr/bin/env bash
# Per-atom K2 scoring of the 2000 MM frames (prep 1-10 x 200, every 10 ps) behind a_0^cl (design §7.3.1), for the atomic
# split. 4 processes on one GPU. Resumable: rerun the same command (complete preps skipped, partial files resumed). 0 MD.
set -euo pipefail
cd /home/ruigengji/E3D/experiments/2026-10-25_eta_hmc
export P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export HERE=/home/ruigengji/E3D/experiments/2026-11-15_acetamide_solvent_cl FRAMES=${FRAMES:-} TAG=${TAG:-}
mkdir -p $HERE/logs
fail=0
printf "%s\n" ${PREPS:-1 2 3 4 5 6 7 8 9 10} | xargs -P ${NPROC:-4} -I{} sh -c \
  '$P -u $HERE/score_k2_atoms.py {} cuda ${FRAMES:+--frames $FRAMES} ${TAG:+--tag $TAG} > $HERE/logs/k2atoms_prep{}$TAG.log 2>&1 && echo "ok prep{}" || { echo "FAILED prep{}"; exit 1; }' \
  || fail=1
if (( fail == 0 )); then echo "ALL DONE $(date '+%F %T')"; else echo "INCOMPLETE $(date '+%F %T')"; exit 1; fi
