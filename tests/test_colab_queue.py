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


def test_queue_filter():
    assert cq.read_queue(["m8_stair"], None) == [("m8_stair", 43), ("m8_stair", 44)]
    assert len(cq.read_queue(None, None)) == 16 and len(cq.read_queue(None, [42])) == 10
    with pytest.raises(SystemExit):
        cq.read_queue(["typo"], None)


@pytest.mark.skipif(not (REPO_ROOT / "data/processed/toc.parquet").exists(), reason="processed data not built")
def test_data_fingerprint_matches():
    assert cq.data_fingerprint(REPO_ROOT / "data/processed") == json.loads(cq.FINGERPRINT.read_text(encoding="utf-8"))
