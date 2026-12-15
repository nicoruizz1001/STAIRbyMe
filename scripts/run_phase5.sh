#!/usr/bin/env bash
# Phase 5 GPU queue: waits for the Phase 4 chain, then trains every variant of configs/ablations.yaml in queue order
# and rebuilds the analysis after each one. Safe to re-run: finished runs are skipped, interrupted runs resume from
# their last finished epoch. A failed run is logged and the queue continues.
# Progress: logs/phase5_chain.log and logs/phase5_<variant>_seed<seed>.out
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
LOG=logs/phase5_chain.log
mkdir -p logs
say() { echo "$(date -Is) $*" >> "$LOG"; }

phase4_finished() {
  local m
  for m in m8_stair m7_flat m6_dsi; do
    [ -f "results/phase4/$m/seed42/training_summary.json" ] || return 1
    [ -f "results/phase4/eval/$m/seed42/summary.json" ] || return 1
    [ -f "results/phase4/eval/${m}_unconstrained/seed42/summary.json" ] || return 1
  done
}

say "waiting for the Phase 4 chain"
until phase4_finished; do
  if tail -n 1 logs/phase4_chain.log | grep -q " FAIL "; then
    say "STOP: the Phase 4 chain failed; fix it, re-run scripts/run_phase4.sh, then this script"; exit 1
  fi
  sleep 60
done

"$PY" scripts/analyze_ablations.py > logs/phase5_analysis.out 2>&1 || say "FAIL  analysis - see logs/phase5_analysis.out"
"$PY" scripts/run_ablation.py --list > logs/phase5_queue.txt || { say "FAIL could not read the queue"; exit 1; }
failed=0
while read -r variant seed status <&3; do
  if [ "$status" = done ]; then say "skip $variant seed$seed (done)"; continue; fi
  say "start $variant seed$seed"
  if "$PY" scripts/run_ablation.py --variant "$variant" --seed "$seed" --resume \
       > "logs/phase5_${variant}_seed${seed}.out" 2>&1 < /dev/null; then
    say "done  $variant seed$seed"
    "$PY" scripts/analyze_ablations.py > logs/phase5_analysis.out 2>&1 || say "FAIL  analysis - see logs/phase5_analysis.out"
  else
    say "FAIL  $variant seed$seed - see logs/phase5_${variant}_seed${seed}.out"; failed=$((failed + 1))
  fi
done 3< logs/phase5_queue.txt
say "QUEUE FINISHED ($failed failed)"
