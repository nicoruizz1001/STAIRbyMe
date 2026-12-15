"""Plain-text progress of the Phase 4 and Phase 5 GPU queues. Read-only: it never touches the training.

Usage:
    python scripts/progress.py            # refresh every 10 s, Ctrl+C to close (or double-click progress.bat)
    python scripts/progress.py --once
"""

from __future__ import annotations

import argparse
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import psutil
import yaml

REPO = Path(__file__).resolve().parents[1]
LOGS, RESULTS = REPO / "logs", REPO / "results"
CORE = ("m8_stair", "m7_flat", "m6_dsi")
# Million training tokens per epoch (docs/ablation_design.md); used only for time estimates.
TOKENS = {"m6_dsi": 0.65, "m7_flat": 0.96, "m8_stair": 1.27, "title_no_toc": 0.69, "flat_numbered": 1.12,
          "m8_no_passages": 0.50, "m8_shuffled": 1.27, "m6_dsi_q10": 0.54, "m6_dsi_q25": 0.56, "m6_dsi_q50": 0.59,
          "m8_stair_q10": 0.82, "m8_stair_q25": 0.90, "m8_stair_q50": 1.02}
FULL_SPEED, SCORING_S = 1136, 720      # tokens/s and seconds per dev scoring at full GPU speed (measured on M8)
SHORT_RUN = 5                          # optimistic number of epochs for a run that has not started
STEP = re.compile(r"^(\S+ \S+?),\d+ .* epoch (\d+) step (\d+)/(\d+) ")


def bar(share: float, width: int = 30) -> str:
    filled = int(round(min(1.0, max(0.0, share)) * width))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {share:4.0%}"


def duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes < 24 * 60 else f"{minutes / 1440:.1f} days"


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []


def running_script() -> str | None:
    for process in psutil.process_iter():
        try:
            if "python" in process.name().lower():
                for arg in process.cmdline()[1:3]:
                    if Path(arg).name in ("train_generative.py", "run_ablation.py", "eval_generative.py"):
                        return Path(arg).name
        except psutil.Error:
            pass
    return None


def speed_share() -> float:
    """Share of the time training may run, from the GPU limiter's log; 1.0 if the limiter is not active."""
    path = LOGS / "gpu_throttle.log"
    if path.exists() and time.time() - path.stat().st_mtime < 300:
        match = re.search(r"training runs (\d+)% of the time", (lines(path) or [""])[-1])
        if match:
            return int(match.group(1)) / 100
    return 1.0


def epoch_seconds(variant: str, share: float) -> float:
    return (TOKENS.get(variant, 1.27) * 1e6 / FULL_SPEED + SCORING_S) / share


def report() -> str:
    train_cfg = yaml.safe_load((REPO / "configs/generative.yaml").read_text(encoding="utf-8"))["train"]
    max_epochs, patience = train_cfg["max_epochs"], train_cfg["patience"]
    queue = yaml.safe_load((REPO / "configs/ablations.yaml").read_text(encoding="utf-8"))["queue"]
    runs = [(4, m, 42, RESULTS / "phase4" / m / "seed42") for m in CORE]
    runs += [(5, v, b["seed"], RESULTS / "phase5/runs" / v / f"seed{b['seed']}") for b in queue for v in b["variants"]]
    evals = [RESULTS / "phase4/eval" / f"{m}{s}" / "seed42/summary.json" for m in CORE for s in ("", "_unconstrained")]
    done = [(directory / "training_summary.json").exists() for *_, directory in runs]
    script, share = running_script(), speed_share()
    eval_left = sum(not e.exists() for e in evals)
    out = [f"ADAPTIVE-STAIR PROGRESS   {datetime.now():%a %d %b %H:%M:%S}", "=" * 58]

    low = high = eval_left * SCORING_S
    current = None
    if script in ("train_generative.py", "run_ablation.py"):
        phase = 4 if script == "train_generative.py" else 5
        current = next((i for i, r in enumerate(runs) if r[0] == phase and not done[i]), None)
    for i, (_, variant, _, _) in enumerate(runs):
        if not done[i] and i != current:
            low += SHORT_RUN * epoch_seconds(variant, share)
            high += max_epochs * epoch_seconds(variant, share)

    if script is None:
        out += ["", "NOTHING IS TRAINING RIGHT NOW."]
        if all(done) and not eval_left:
            out[-1] = "ALL RUNS ARE FINISHED."
        else:
            out += ["Between two runs this is normal for a minute. Otherwise restart:",
                    "  bash scripts/run_phase4.sh   then   bash scripts/run_phase5.sh"]
    elif current is None:
        chain = lines(LOGS / "phase4_chain.log")
        out += ["", f"Now:    final scoring ({chain[-1].split()[-1] if chain else '?'}), about {duration(SCORING_S)} each"]
    else:
        phase, variant, seed, directory = runs[current]
        out += ["", f"Now:    Phase {phase}, {variant}, seed {seed}"]
        log_lines = lines(LOGS / f"phase{phase}_{variant}.log")
        steps = [m for m in map(STEP.match, log_lines[-400:]) if m]
        history = pd.read_csv(directory / "epochs.csv") if (directory / "epochs.csv").exists() else pd.DataFrame()
        finished = len(history)
        train_s = TOKENS.get(variant, 1.27) * 1e6 / FULL_SPEED / share
        total_s, within = epoch_seconds(variant, share), 0.0
        # the last step line belongs to the epoch in progress only if that epoch is not in epochs.csv yet
        if steps and int(steps[-1].group(2)) == finished + 1:
            stamp, _, step, n = steps[-1].groups()
            age = (datetime.now() - datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")).total_seconds()
            if int(step) < int(n):
                within = train_s * int(step) / int(n)
                out.append(f"Epoch:  {finished + 1} of at most {max_epochs}, training step {step}/{n}")
                if age > 600:
                    out.append(f"        WARNING: no new step for {duration(age)} (did the laptop sleep?)")
            else:
                within = min(total_s * 0.99, train_s + age)
                out.append(f"Epoch:  {finished + 1} of at most {max_epochs}, trained, now scoring on dev")
        else:
            out.append(f"Epoch:  {finished + 1} of at most {max_epochs}, starting")
        out.append(f"        {bar(within / total_s)}  about {duration(total_s - within)} left in this epoch")
        stale = 0
        if finished:
            scores = list(zip(history["dev_macro_recall@1"], history["dev_macro_mrr@10"]))
            best = scores.index(max(scores))
            stale = finished - 1 - best
            out.append("Scores: " + "  ".join(f"{r:.3f}" for r, _ in scores)
                       + f"   (dev Recall@1 per epoch, best: epoch {best + 1})")
        left = total_s - within
        low += left + max(0, min(patience - stale, max_epochs - finished) - 1) * total_s
        high += left + max(0, max_epochs - finished - 1) * total_s

    out.append("")
    for phase in (4, 5):
        flags = [d for d, r in zip(done, runs) if r[0] == phase]
        out.append(f"Phase {phase}: {bar(sum(flags) / len(flags))}  {sum(flags)} of {len(flags)} models trained")
    waiting = [f"{v}{'' if s == 42 else f' (seed {s})'}" for i, (_, v, s, _) in enumerate(runs)
               if not done[i] and i != current]
    if waiting:
        out.append("Next:    " + ", ".join(waiting[:3]) + (f", and {len(waiting) - 3} more" if len(waiting) > 3 else ""))
    if low:
        out += ["", f"Time left for everything: {duration(low)} to {duration(high)}",
                f"Finish between:           {datetime.now() + timedelta(seconds=low):%a %d %b %H:%M} and "
                f"{datetime.now() + timedelta(seconds=high):%a %d %b %H:%M}",
                "(a range, because each model stops early once it stops improving)"]
    failed = [x for name in ("phase4_chain.log", "phase5_chain.log") for x in lines(LOGS / name)[-1:] if " FAIL " in x]
    out += [f"PROBLEM: {x}" for x in failed]
    out += ["", f"GPU limit: {'on, training runs ' + format(share, '.0%') + ' of the time' if share < 1 else 'off'}"]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="print once and exit")
    parser.add_argument("--every", type=float, default=10, help="seconds between refreshes")
    args = parser.parse_args()
    try:
        while True:
            try:
                text = report()
            except (OSError, ValueError, KeyError) as error:       # a file was being replaced while we read it
                text = f"could not read the progress files, trying again ({error})"
            if args.once:
                print(text)
                return
            os.system("cls" if os.name == "nt" else "clear")
            print(text + "\n\nCtrl+C closes this window; training keeps running.", flush=True)
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
