"""Colab queue: checkpoints survive a disconnect, finished runs are skipped, damaged uploads are not used."""

import json
import sys

import pytest

from adaptive_stair.utils.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import colab_queue as cq  # noqa: E402

# Stands in for run_ablation.py: 3 epochs, resumes from last/, optionally dies in the middle of an epoch.
FAKE = """
import json, pathlib, sys, time
weights, results, die_in = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
state = weights / "last" / "trainer_state.json"
done = json.loads(state.read_text())["epoch"] if state.exists() else 0
results.mkdir(parents=True, exist_ok=True)
(results / "started_at.txt").write_text(str(done + 1))
for epoch in range(done + 1, 4):
    if epoch == die_in:
        sys.exit(1)
    for name in ("last", "best_adapter"):
        (weights / name).mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"epoch": epoch}))
    (weights / "best_adapter" / "w.bin").write_text(f"weights {epoch}")
    (results / "epochs.csv").write_text("epoch" + "".join(f"\\n{e}" for e in range(1, epoch + 1)) + "\\n")
    time.sleep(0.6)
(results / "training_summary.json").write_text("{}")
"""


def _run(store, die_in=0):
    command = [sys.executable, "-c", FAKE, str(store.weights("v", 1)), str(store.results("v", 1)), str(die_in)]
    return cq.run_one(store, "v", 1, command, {"gpu": "test"}, poll=0.05)


def test_run_continues_on_a_new_machine_and_is_then_finished(tmp_path):
    drive = tmp_path / "drive"
    first = cq.Store(tmp_path / "machine1", drive)
    first.repo.mkdir()
    assert not _run(first, die_in=3)                       # session ends in epoch 3
    assert not first.is_finished("v", 1)

    second = cq.Store(tmp_path / "machine2", drive)        # empty disk, same Drive
    second.repo.mkdir()
    assert _run(second)
    assert (second.results("v", 1) / "started_at.txt").read_text() == "3"
    assert second.is_finished("v", 1)
    assert (drive / "adapters/v/seed1/w.bin").read_text() == "weights 3"
    sessions = (drive / "finished/v/seed1/machine.jsonl").read_text().splitlines()
    assert [json.loads(s)["from_epoch"] for s in sessions] == [1, 3]

    third = cq.Store(tmp_path / "machine3", drive)
    third.restore_finished("v", 1)
    assert (third.results("v", 1) / "training_summary.json").exists()


def test_damaged_or_interrupted_uploads_fall_back_to_the_previous_checkpoint(tmp_path):
    store = cq.Store(tmp_path / "repo", tmp_path / "drive")
    (store.weights("v", 1) / "last").mkdir(parents=True)
    (store.weights("v", 1) / "last.tmp").mkdir()
    (store.weights("v", 1) / "last.tmp" / "partial").write_text("x")
    for epoch in (1, 2, 3):
        (store.weights("v", 1) / "last" / "state").write_text(str(epoch))
        store.save_checkpoint("v", 1, epoch)
    assert sorted(p.name for p in store.drive.glob("*.tar")) == ["checkpoint_0.tar", "checkpoint_1.tar"]
    newest = store._slots()[0]
    with open(store.drive / f"checkpoint_{newest['slot']}.tar", "r+b") as fh:
        fh.truncate(100)                                   # the disconnect hit during the upload
    assert store.restore_checkpoint("v", 1) == 2
    assert (store.weights("v", 1) / "last" / "state").read_text() == "2"
    assert not (store.weights("v", 1) / "last.tmp").exists()
    assert store.restore_checkpoint("other", 1) is None


def test_bundle_comes_back_without_overwriting_a_different_local_run(tmp_path):
    colab, laptop = cq.Store(tmp_path / "colab", tmp_path / "drive"), tmp_path / "laptop"
    for run in (("m8_stair", 42), ("m8_shuffled", 42)):
        (colab.results(*run)).mkdir(parents=True)
        (colab.results(*run) / "training_summary.json").write_text("colab")
        (colab.weights(*run) / "best_adapter").mkdir(parents=True)
        (colab.weights(*run) / "best_adapter" / "w").write_text("colab")
        colab.save_finished(*run)
    archive = cq.make_bundle(colab, [("m8_stair", 42), ("m8_shuffled", 42)])
    for part in ("results/phase4/m8_stair/seed42", "experiments/phase4/m8_stair/seed42/last"):
        (laptop / part).mkdir(parents=True)
        (laptop / part / "partial").write_text("laptop")
    cq.import_bundle(laptop, archive)
    assert (laptop / "results/phase4/m8_stair/seed42/training_summary.json").read_text() == "colab"
    assert not (laptop / "results/phase4/m8_stair/seed42/partial").exists()
    assert (laptop / "experiments/phase4/m8_stair/seed42/best_adapter/w").exists()
    assert (laptop / "results/phase5/runs/m8_shuffled/seed42/training_summary.json").exists()
    assert len(list((laptop / "experiments/superseded").rglob("partial"))) == 2          # kept, not lost
    assert cq.import_bundle(laptop, archive) == []                                         # importing twice is harmless


def test_interrupted_run_continues_first(tmp_path):
    store, queue = cq.Store(tmp_path / "repo", tmp_path / "drive"), [("a", 42), ("b", 42), ("v", 1)]
    assert cq.interrupted_first(queue, store) == queue
    (store.weights("v", 1) / "best_adapter").mkdir(parents=True)
    store.results("v", 1).mkdir(parents=True)
    (store.results("v", 1) / "epochs.csv").write_text("epoch\n1\n")
    store.save_checkpoint("v", 1, 1)
    assert cq.interrupted_first(queue, store) == [("v", 1), ("a", 42), ("b", 42)]
    assert cq.interrupted_first(queue[:2], store) == queue[:2]             # filtered out by --variants or --seeds
    store.save_finished("v", 1)
    assert cq.interrupted_first(queue, store) == queue


def test_queue_filter():
    assert cq.read_queue(["m8_stair"], None) == [("m8_stair", 42), ("m8_stair", 43), ("m8_stair", 44)]
    assert len(cq.read_queue(None, None)) == 24 and len(cq.read_queue(None, [42])) == 18
    assert cq.read_queue(None, None)[-5:] == [(f"m8_oof_fold{k}", 42) for k in range(5)]     # Phase 6, last
    command = cq.training_command("m8_oof_fold3", 42)
    assert command[command.index("--fold") + 1] == "3" and command[command.index("--model") + 1] == "m8_stair"
    store = cq.Store(REPO_ROOT, REPO_ROOT / "experiments" / "_unused_drive")
    assert store.results("m8_oof_fold3", 42) == REPO_ROOT / "results/phase6/oof/m8_oof_fold3/seed42"
    assert cq.read_queue(None, None)[:3] == [("m8_stair", 42), ("m7_flat", 42), ("m6_dsi", 42)]
    assert "scripts/train_generative.py" in cq.training_command("m8_stair", 42)         # Phase 4 run
    assert "scripts/run_ablation.py" in cq.training_command("m8_stair", 43)             # Phase 5 extra seed
    with pytest.raises(SystemExit):
        cq.read_queue(["typo"], None)


@pytest.mark.skipif(not (REPO_ROOT / "data/processed/toc.parquet").exists(), reason="processed data not built")
def test_data_fingerprint_matches():
    assert cq.data_fingerprint(REPO_ROOT / "data/processed") == json.loads(cq.FINGERPRINT.read_text(encoding="utf-8"))
