"""Hold average GPU use near a target by briefly pausing the training process (no admin rights needed).

Every cycle the training process runs for a while and is then suspended for the rest. The running share is adjusted
from the GPU use measured with nvidia-smi (all apps together). Pausing changes only speed, never results.
Only training is throttled (train_generative.py, run_ablation.py). The final Phase 4 evaluations (eval_generative.py)
run at full speed, because they measure query latency. Epoch times in the training logs do include the pauses.

Usage:
    python scripts/gpu_throttle.py --target 70      # Ctrl+C or --stop ends it; training then runs at full speed
    python scripts/gpu_throttle.py --stop
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[1]
STOP, LOG = REPO / "logs" / "gpu_throttle.stop", REPO / "logs" / "gpu_throttle.log"
SCRIPTS = ("train_generative.py", "run_ablation.py")
CYCLE, SAMPLE, MIN_SHARE = 10.0, 0.5, 0.3


def _is_python_running(process: psutil.Process, names: tuple[str, ...]) -> bool:
    try:
        return "python" in process.name().lower() and any(Path(a).name in names for a in process.cmdline()[1:3])
    except psutil.Error:
        return False


def find(names: tuple[str, ...]) -> list[psutil.Process]:
    return [p for p in psutil.process_iter() if _is_python_running(p, names)]


def each(processes: list[psutil.Process], action: str) -> None:
    for process in processes:
        try:
            getattr(process, action)()
        except psutil.Error:
            pass                                      # it has just finished


def gpu_use() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return float(out.stdout.split()[0])


def sample_for(seconds: float, samples: list[float]) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        samples.append(gpu_use())
        time.sleep(max(0.0, min(SAMPLE, end - time.monotonic())))


def log(text: str) -> None:
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=float, default=70.0, help="average GPU use in percent")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    if args.stop:
        STOP.touch()
        print("the throttle stops within one cycle")
        return
    if not 30 <= args.target <= 100:
        parser.error("--target must be between 30 and 100")
    me = psutil.Process()
    family = {me.pid, *(p.pid for p in me.parents())}          # the venv launcher is a second python process
    if any(p.pid not in family for p in find((Path(__file__).name,))):
        parser.error("already running; use --stop first")
    STOP.unlink(missing_ok=True)
    share, history, last_log = args.target / 100, [], time.monotonic()
    paused: list[psutil.Process] = []
    log(f"start, target {args.target:.0f}%")
    each([p for p in find(SCRIPTS) if p.status() == psutil.STATUS_STOPPED], "resume")    # left over from a killed helper
    try:
        while not STOP.exists():
            targets = find(SCRIPTS)
            if not targets:
                time.sleep(CYCLE)
                continue
            samples: list[float] = []
            sample_for(CYCLE * share, samples)
            if share < 1:
                paused = targets
                each(paused, "suspend")
                try:
                    sample_for(CYCLE * (1 - share), samples)
                finally:
                    each(paused, "resume")
                    paused = []
            use = sum(samples) / len(samples)
            history.append(use)
            share = min(1.0, max(MIN_SHARE, share + 0.2 * (args.target - use) / 100))
            if time.monotonic() - last_log > 60:
                log(f"average GPU use {sum(history) / len(history):.0f}%, training runs {share:.0%} of the time")
                history, last_log = [], time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        each(paused, "resume")
        STOP.unlink(missing_ok=True)
        log("stopped, training runs at full speed")


if __name__ == "__main__":
    main()
