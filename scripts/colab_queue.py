"""Train the Phase 4 models and the Phase 5 queue on Google Colab, with everything that matters on Drive.

The three Phase 4 models (seed 42) come first, then the queue of configs/ablations.yaml, then the five Phase 6
out-of-fold M8 runs (m8_oof_fold0-4, scripts/train_generative.py --fold k). Colab deletes its disk when a
session ends, so this script wraps scripts/train_generative.py and scripts/run_ablation.py:
* after every epoch, the checkpoint and curves of the current run are saved to Drive (two alternating files, so a
  disconnect during a save still leaves the previous one);
* a finished run's results and best adapter are copied to Drive;
* on start, finished runs are restored and skipped, and the interrupted run continues from its last saved epoch.
Use one Colab session at a time per Drive folder. Notebook: notebooks/02_phase5_colab.ipynb.

Usage:
    python scripts/colab_queue.py --drive /content/drive/MyDrive/adaptive_stair [--variants m8_shuffled ...] [--seeds 42]
    python scripts/colab_queue.py --drive ... --status
    python scripts/colab_queue.py --check-data          # is the rebuilt dataset identical to the original?
    python scripts/colab_queue.py --drive ... --zip     # bundle finished results for the laptop
    python scripts/colab_queue.py --import-zip adaptive_stair_results.zip      # on the laptop
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
FINGERPRINT = REPO / "configs" / "data_fingerprint.json"
POLL_SECONDS = 5
CORE, CORE_SEED = ("m8_stair", "m7_flat", "m6_dsi"), 42          # the Phase 4 models
OOF = tuple(f"m8_oof_fold{k}" for k in range(5))                  # Phase 6 out-of-fold M8 (seed 42)


def is_phase4(variant: str, seed: int) -> bool:
    return variant in CORE and seed == CORE_SEED


class Store:
    """Files of the queue on this machine (``repo``) and on Drive (``drive``)."""

    def __init__(self, repo: Path, drive: Path) -> None:
        self.repo, self.drive = Path(repo), Path(drive)
        self.drive.mkdir(parents=True, exist_ok=True)

    def results(self, variant: str, seed: int) -> Path:
        root = ("results/phase4" if is_phase4(variant, seed) else "results/phase6/oof" if variant in OOF
                else "results/phase5/runs")
        return self.repo / root / variant / f"seed{seed}"

    def weights(self, variant: str, seed: int) -> Path:
        root = ("experiments/phase4" if is_phase4(variant, seed) else "experiments/phase6/oof" if variant in OOF
                else "experiments/phase5")
        return self.repo / root / variant / f"seed{seed}"

    def finished_dir(self, variant: str, seed: int) -> Path:
        return self.drive / "finished" / variant / f"seed{seed}"

    def is_finished(self, variant: str, seed: int) -> bool:
        return (self.finished_dir(variant, seed) / "COMPLETE").exists()

    # ---------------------------------------------------------------- checkpoints

    def _slots(self) -> list[dict]:
        """Valid checkpoints on Drive, newest first."""
        found = []
        for i in (0, 1):
            meta, tar = self.drive / f"checkpoint_{i}.json", self.drive / f"checkpoint_{i}.tar"
            try:
                info = json.loads(meta.read_text(encoding="utf-8"))
                if info["valid"] and tar.stat().st_size == info["size"]:
                    found.append({**info, "slot": i})
            except (OSError, ValueError, KeyError):
                continue
        return sorted(found, key=lambda s: -s["saved_at"])

    def save_checkpoint(self, variant: str, seed: int, epoch: int) -> None:
        newest = self._slots()[:1]
        slot = 1 - newest[0]["slot"] if newest else 0
        local = self.repo / "experiments" / "checkpoint_upload.tar"
        local.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local, "w") as tar:
            for directory in (self.weights(variant, seed), self.results(variant, seed)):
                for path in sorted(p for p in directory.rglob("*") if p.is_file()):
                    if not any(part.endswith((".tmp", ".old")) for part in path.parts):
                        tar.add(path, arcname=path.relative_to(self.repo).as_posix())
        # Files are overwritten in place, never deleted: deleted files would pile up in the Drive trash.
        meta = self.drive / f"checkpoint_{slot}.json"
        meta.write_text(json.dumps({"valid": False}), encoding="utf-8")
        shutil.copyfile(local, self.drive / f"checkpoint_{slot}.tar")
        meta.write_text(json.dumps({"valid": True, "variant": variant, "seed": seed, "epoch": epoch,
                                    "size": local.stat().st_size, "saved_at": time.time()}), encoding="utf-8")
        local.unlink()

    def restore_checkpoint(self, variant: str, seed: int) -> int | None:
        """Unpack the newest usable checkpoint of this run. Returns its epoch, or None."""
        for info in self._slots():
            if (info["variant"], info["seed"]) != (variant, seed):
                continue
            try:
                for directory in (self.weights(variant, seed), self.results(variant, seed)):
                    shutil.rmtree(directory, ignore_errors=True)
                with tarfile.open(self.drive / f"checkpoint_{info['slot']}.tar") as tar:
                    tar.extractall(self.repo, filter="data")
                return info["epoch"]
            except (OSError, tarfile.TarError) as error:
                print(f"checkpoint_{info['slot']} is unreadable ({error}); trying the other one", flush=True)
        return None

    # ---------------------------------------------------------------- finished runs

    def save_finished(self, variant: str, seed: int) -> None:
        target = self.finished_dir(variant, seed)
        shutil.copytree(self.results(variant, seed), target, dirs_exist_ok=True)
        shutil.copytree(self.weights(variant, seed) / "best_adapter",
                        self.drive / "adapters" / variant / f"seed{seed}", dirs_exist_ok=True)
        (target / "COMPLETE").write_text(datetime.now().isoformat(), encoding="utf-8")       # written last

    def restore_finished(self, variant: str, seed: int) -> None:
        shutil.copytree(self.finished_dir(variant, seed), self.results(variant, seed), dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("COMPLETE"))


def finished_epochs(results: Path) -> int:
    path = results / "epochs.csv"
    return max(0, len(path.read_text(encoding="utf-8").splitlines()) - 1) if path.exists() else 0


def machine_info(repo: Path) -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                                         text=True).stdout.strip()}
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    return info


def run_one(store: Store, variant: str, seed: int, command: list[str], info: dict, poll: float = POLL_SECONDS) -> bool:
    """Train one run, saving a checkpoint to Drive after every epoch. True if it finished."""
    results = store.results(variant, seed)
    saved = store.restore_checkpoint(variant, seed)
    print(f"\n=== {variant} seed{seed}: " + (f"continuing after epoch {saved}" if saved else "starting"), flush=True)
    results.mkdir(parents=True, exist_ok=True)
    # one line per session, so a run that moved between GPUs shows all of them
    with open(results / "machine.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**info, "from_epoch": (saved or 0) + 1}) + "\n")
    epochs = finished_epochs(results)
    process = subprocess.Popen(command, cwd=store.repo)
    try:
        while process.poll() is None:
            time.sleep(poll)
            now = finished_epochs(results)
            if now > epochs:                      # epochs.csv is written after the checkpoint is in place
                epochs = now
                try:
                    store.save_checkpoint(variant, seed, epochs)
                    print(f"=== {variant} seed{seed}: epoch {epochs} saved to Drive", flush=True)
                except OSError as error:
                    print(f"=== WARNING: epoch {epochs} NOT saved to Drive: {error}", flush=True)
    except BaseException:                         # "Stop" in the notebook: do not leave the training running
        process.terminate()
        process.wait()
        raise
    done_file = "oof_summary.json" if variant in OOF else "training_summary.json"   # written last
    if process.returncode != 0 or not (results / done_file).exists():
        print(f"=== FAILED: {variant} seed{seed} (exit code {process.returncode})", flush=True)
        return False
    store.save_finished(variant, seed)
    shutil.rmtree(store.weights(variant, seed) / "last", ignore_errors=True)
    print(f"=== {variant} seed{seed}: finished and saved to Drive", flush=True)
    return True


def read_queue(variants: list[str] | None, seeds: list[int] | None) -> list[tuple[str, int]]:
    blocks = yaml.safe_load((REPO / "configs/ablations.yaml").read_text(encoding="utf-8"))["queue"]
    queue = ([(m, CORE_SEED) for m in CORE] + [(v, b["seed"]) for b in blocks for v in b["variants"]]
             + [(v, CORE_SEED) for v in OOF])
    unknown = set(variants or []) - {v for v, _ in queue}
    if unknown:
        raise SystemExit(f"not in the queue: {sorted(unknown)}")
    return [(v, s) for v, s in queue if (not variants or v in variants) and (not seeds or s in seeds)]


def interrupted_first(queue: list[tuple[str, int]], store: Store) -> list[tuple[str, int]]:
    """Continue the interrupted run before anything else: Drive holds checkpoints of one run only, so starting another
    run would overwrite them."""
    saved = next(((s["variant"], s["seed"]) for s in store._slots()), None)
    if saved is None or saved not in queue or store.is_finished(*saved):
        return queue
    return [saved] + [run for run in queue if run != saved]


def training_command(variant: str, seed: int) -> list[str]:
    if variant in OOF:
        return [sys.executable, "scripts/train_generative.py", "--model", "m8_stair", "--fold",
                variant.removeprefix("m8_oof_fold"), "--seed", str(seed), "--resume"]
    if is_phase4(variant, seed):
        return [sys.executable, "scripts/train_generative.py", "--model", variant, "--seed", str(seed), "--resume"]
    return [sys.executable, "scripts/run_ablation.py", "--variant", variant, "--seed", str(seed), "--resume"]


def make_bundle(store: Store, done: list[tuple[str, int]]) -> Path:
    """Zip of every finished run's results, plus the Phase 4 adapters (the laptop still evaluates those)."""
    root = store.repo / "experiments" / "bundle"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    for variant, seed in done:
        shutil.copytree(store.finished_dir(variant, seed), root / store.results(variant, seed).relative_to(store.repo),
                        ignore=shutil.ignore_patterns("COMPLETE"))
        if is_phase4(variant, seed):
            shutil.copytree(store.drive / "adapters" / variant / f"seed{seed}",
                            root / store.weights(variant, seed).relative_to(store.repo) / "best_adapter")
    archive = shutil.make_archive(str(store.repo / "experiments" / "adaptive_stair_results"), "zip", root)
    target = store.drive / "adaptive_stair_results.zip"
    shutil.copyfile(archive, target)
    shutil.rmtree(root)
    return target


def import_bundle(repo: Path, archive: Path) -> list[str]:
    """Unpack a bundle into ``repo``. A different local version of a run is moved to experiments/superseded/, not
    overwritten, so an interrupted laptop run and a Colab run are never mixed."""
    incoming = repo / "experiments" / "incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    shutil.unpack_archive(archive, incoming)
    old = repo / "experiments" / "superseded" / f"replaced_{datetime.now():%Y-%m-%d_%H%M%S}"
    imported = []
    for new in sorted(p for p in incoming.rglob("seed*") if p.is_dir()):
        relative = new.relative_to(incoming)
        target = repo / relative
        if target.exists():
            def content(directory: Path) -> dict[str, bytes]:
                return {p.relative_to(directory).as_posix(): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
            if content(target) == content(new):
                continue
            (old / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(target), str(old / relative))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(new), str(target))
        imported.append(relative.as_posix())
    shutil.rmtree(incoming)
    return imported


def data_fingerprint(processed: Path) -> dict[str, str]:
    """Hashes of exactly the content that training and evaluation use, independent of parquet file details."""
    import pandas as pd

    def digest(frame: pd.DataFrame, columns: list[str]) -> str:
        rows = [[list(v) if hasattr(v, "__len__") and not isinstance(v, str) else
                 (None if v is None or v != v else v.item() if hasattr(v, "item") else v) for v in row]
                for row in frame[columns].itertuples(index=False, name=None)]
        return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()

    read = lambda name: pd.read_parquet(processed / name)      # noqa: E731
    return {"documents": digest(read("documents.parquet"), ["section_id", "domain", "text"]),
            "queries": digest(read("queries.parquet"), ["query_uid", "domain", "split", "query", "gold_section_id",
                                                        "use_for_development", "dev_twin_free"]),
            "toc": digest(read("toc.parquet"), ["node_id", "domain", "number", "depth", "title", "heading_text",
                                                "in_corpus", "children"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", type=Path)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--import-zip", type=Path)
    args = parser.parse_args()

    if args.check_data:
        expected = json.loads(FINGERPRINT.read_text(encoding="utf-8"))
        actual = data_fingerprint(REPO / "data/processed")
        wrong = [k for k in expected if expected[k] != actual[k]]
        if wrong:
            raise SystemExit(f"DATA DIFFERS from the original dataset: {wrong}. Do not train on it.")
        print("Dataset is identical to the original.")
        return
    if args.import_zip:
        imported = import_bundle(REPO, args.import_zip.resolve())
        print("\n".join([*imported, f"{len(imported)} folders imported"]))
        return
    if args.drive is None:
        parser.error("--drive is required")
    store, queue = Store(REPO, args.drive), read_queue(args.variants, args.seeds)
    done = [run for run in queue if store.is_finished(*run)]
    if args.status:
        for variant, seed in queue:
            saved = next((s["epoch"] for s in store._slots() if (s["variant"], s["seed"]) == (variant, seed)), None)
            state = "done" if (variant, seed) in done else f"epoch {saved} saved" if saved else "waiting"
            print(f"{variant:16} seed{seed}  {state}")
        print(f"{len(done)} of {len(queue)} runs finished")
        return
    for run in done:
        store.restore_finished(*run)
    if args.zip:
        print(f"{len(done)} finished runs in {make_bundle(store, done)}")
        return

    info, failed = machine_info(REPO), []
    print(f"{len(done)} of {len(queue)} runs already finished. This machine: {info.get('gpu')}", flush=True)
    for variant, seed in interrupted_first(queue, store):
        if (variant, seed) in done:
            continue
        if run_one(store, variant, seed, training_command(variant, seed), info):
            count = sum(store.is_finished(*run) for run in queue)
            print(f"=== OVERALL [{'#' * count}{'-' * (len(queue) - count)}] {count} of {len(queue)} runs finished",
                  flush=True)
        else:
            failed.append(f"{variant} seed{seed}")
            if len(failed) == 2:
                raise SystemExit(f"two runs failed ({', '.join(failed)}); stopping so no GPU time is wasted")
    print("\nQUEUE FINISHED" + (f", failed: {failed}" if failed else ""), flush=True)


if __name__ == "__main__":
    main()
