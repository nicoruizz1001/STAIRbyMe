#!/usr/bin/env bash
# Long GPU chain: M5 zero-shot on dev, then train + evaluate M8, M7, M6 (roadmap 3.10, 4.7, 4.9, 4.14).
# Safe to re-run: finished evaluations are skipped and training resumes from the last finished epoch.
# Progress: logs/phase4_chain.log (one line per step) and logs/phase4_<step>.out (full output).
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
LOG=logs/phase4_chain.log
mkdir -p logs

step() {  # step <name> <done-marker-file> <command...>
  local name=$1 marker=$2; shift 2
  if [ -n "$marker" ] && [ -f "$marker" ]; then echo "$(date -Is) skip $name (done)" >> "$LOG"; return 0; fi
  echo "$(date -Is) start $name" >> "$LOG"
  if "$@" > "logs/phase4_${name}.out" 2>&1; then
    echo "$(date -Is) done  $name" >> "$LOG"
  else
    echo "$(date -Is) FAIL  $name (exit $?) - see logs/phase4_${name}.out" >> "$LOG"; exit 1
  fi
}

step m5_zero_shot results/phase3/zero_shot_llm/summary.json $PY scripts/run_baselines.py --models zero_shot_llm
for m in m8_stair m7_flat m6_dsi; do
  step "train_$m" "results/phase4/$m/seed42/training_summary.json" $PY scripts/train_generative.py --model "$m" --resume
  step "eval_$m" "results/phase4/eval/$m/seed42/summary.json" $PY scripts/eval_generative.py --model "$m"
  step "eval_${m}_unconstrained" "results/phase4/eval/${m}_unconstrained/seed42/summary.json" \
       $PY scripts/eval_generative.py --model "$m" --unconstrained
done
step dev_overlap_sensitivity "" $PY scripts/dev_overlap_sensitivity.py
if [ -d results/phase5/runs ]; then
  step refresh_ablations "" $PY scripts/analyze_ablations.py
fi
echo "$(date -Is) ALL DONE" >> "$LOG"
