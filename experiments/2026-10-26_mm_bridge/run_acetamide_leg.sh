#!/usr/bin/env bash
# acetamide solvent leg, MM side of K2 (K2_DECISION_2026-11-07.md §2-§3): groupwise bridge G1-G2 (S0 -> S2, 49 windows,
# same grid as the CypD-8 production chain) at 298.15 K, adjacent BAR, then per-atom MM path derivatives b_(k,i).
# Reps run in parallel on one GPU. Resumable: rerunning the same command reuses finished windows / derivative files.
# Smoke:      REPS=1 TAG=_smoke EQUIL_PS=2 PROD_PS=10 ./run_acetamide_leg.sh
# Production: ./run_acetamide_leg.sh                (rep1-3, 100 + 500 ps per window)
# Ends with ALL DONE only if every run, analysis, eval and report finished.
set -euo pipefail
cd /home/ruigengji/E3D/experiments/2026-10-26_mm_bridge
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONDONTWRITEBYTECODE=1
SYS=acetamide
ELEC=1,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0
VDW=1,0.9,0.8,0.7,0.6,0.5,0.4,0.35,0.3,0.25,0.2,0.15,0.1,0.05,0
REPS=${REPS:-"1 2 3"}
TAG=${TAG:-}
EQUIL_PS=${EQUIL_PS:-100}
PROD_PS=${PROD_PS:-500}
L=logs/acetamide${TAG}
mkdir -p logs
echo "=== $(date '+%F %T') host $(hostname) reps [$REPS] tag [$TAG] ${EQUIL_PS}+${PROD_PS} ps/window"
pids=()
for r in $REPS; do
  ( $P -B -u bridge_mm.py run $SYS $r --tag "$TAG" --groups 1,2 --elec $ELEC --vdw $VDW \
        --equil-ps $EQUIL_PS --prod-ps $PROD_PS --frame-ps 1 \
    && $P -B bridge_mm.py analyze $SYS $r --tag "$TAG" > ${L}_rep${r}_analyze.log 2>&1 \
    && for k in 1 2; do $P -B -u atom_deriv.py eval $SYS $r --tag "$TAG" --group $k --check 5 || exit 1; done \
  ) > ${L}_rep$r.log 2>&1 &
  pids+=($!)
done
fail=0
i=0
for r in $REPS; do
  if wait ${pids[$i]}; then echo "rep $r run/analyze/eval ok"; else echo "rep $r FAILED (${L}_rep$r.log)"; fail=$((fail + 1)); fi
  i=$((i + 1))
done
for r in $REPS; do
  for k in 1 2; do
    $P -B atom_deriv.py report $SYS $r --tag "$TAG" --group $k > ${L}_G${k}_rep${r}_report.log 2>&1 \
      || { echo "rep $r G$k report FAILED"; fail=$((fail + 1)); }
  done
done
if (( fail == 0 )); then echo "ALL DONE $(date '+%F %T')"; else echo "INCOMPLETE $(date '+%F %T'): $fail failures"; exit 1; fi
