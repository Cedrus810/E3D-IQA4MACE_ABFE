#!/usr/bin/env bash
# Per-atom K2 scoring of CypD-8 S0 MM frames (21 reps x 50 frames, every 10 ps) for design §7.3.1 / §7.5.
# NPROC processes on one GPU. Resumable: rerun the same command (complete reps skipped, partial files resumed). 0 MD.
set -euo pipefail
cd /home/ruigengji/E3D/experiments/2026-10-25_eta_hmc
export P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export HERE=/home/ruigengji/E3D/experiments/2026-11-16_cypd8_solvent_cl FRAMES=${FRAMES:-} TAG=${TAG:-}
mkdir -p $HERE/logs
fail=0
printf "%s\n" ${REPS:-$(seq 1 21)} | xargs -P ${NPROC:-4} -I{} sh -c \
  '$P -u $HERE/score_k2_atoms.py {} cuda ${FRAMES:+--frames $FRAMES} ${TAG:+--tag $TAG} > $HERE/logs/k2atoms_rep{}$TAG.log 2>&1 && echo "ok rep{}" || { echo "FAILED rep{}"; exit 1; }' \
  || fail=1
if (( fail == 0 )); then echo "ALL DONE $(date '+%F %T')"; else echo "INCOMPLETE $(date '+%F %T')"; exit 1; fi
