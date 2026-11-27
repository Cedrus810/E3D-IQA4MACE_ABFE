#!/usr/bin/env bash
# CypD-8 complex S0 research trial (PLAN.md): 1) S0 MM MD, 3 IBS starts in parallel on the GPU (100 ps + 1 ns, 2 ps frames);
# 2) trial-Omega K2 scoring on CPU (GPU scoring of the ~530-atom float64 clusters is not smoke-tested: OOM on the
# 11 GB 2080 Ti), r = 0.5 nm every 20 ps (3 x 50 frames); 3) r = 0.8 nm on 7 frames per rep. 0 head, 0 restraint.
# Resumable: rerun the same command (finished MD chunks and scored frames are kept).
set -euo pipefail
cd /home/ruigengji/E3D/experiments/2026-11-24_cypd8_complex_S0_trial
export P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
NCPU=${NCPU:-32}
mkdir -p logs
fail=0
echo "=== MD $(date '+%F %T')"
printf "%s\n" 1 2 3 | OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 xargs -P 3 -I{} sh -c \
  '$P -u md_S0.py {} > logs/md_rep{}.log 2>&1 && echo "md ok rep{}" || { echo "md FAILED rep{}"; exit 1; }' || fail=1
(( fail == 0 )) || { echo "INCOMPLETE $(date '+%F %T')"; exit 1; }
export TH=$(( NCPU / 3 ))
echo "=== scoring r=0.5 $(date '+%F %T') ($TH threads x 3)"
printf "%s\n" 1 2 3 | xargs -P 3 -I{} sh -c \
  'OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH $P -u score_complex.py {} cpu --stride 10 --radius 0.5 > logs/score_rep{}_r0.5.log 2>&1 && echo "score ok rep{}" || { echo "score FAILED rep{}"; exit 1; }' || fail=1
echo "=== scoring r=0.8 $(date '+%F %T')"
printf "%s\n" 1 2 3 | xargs -P 3 -I{} sh -c \
  'OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH $P -u score_complex.py {} cpu --stride 75 --radius 0.8 > logs/score_rep{}_r0.8.log 2>&1 && echo "score0.8 ok rep{}" || { echo "score0.8 FAILED rep{}"; exit 1; }' || fail=1
if (( fail == 0 )); then echo "ALL DONE $(date '+%F %T')"; else echo "INCOMPLETE $(date '+%F %T')"; exit 1; fi
