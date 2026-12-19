"""Check the isolated recovery runner without launching the historical search."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import recover_two_edge_case1_v1 as recovery


def small_forward(output):
    config = recovery.read_json(ROOT / "configs/pure_pwe_math_inverse_v1.json")
    config.update(search_cutoff=2, independent_check_cutoff=3, full_path_start=.37,
                  full_path_step=.41, full_path_count=5, projector_quadrature_order=32)
    return recovery.RecoveryQuadratureForward(config, output, "test")


@pytest.fixture
def scratch():
    with TemporaryDirectory(prefix="r") as directory:
        yield Path(directory)


@pytest.fixture
def finalized(scratch):
    forward = small_forward(scratch / "old")
    result = forward.evaluate([.5, .5])
    canonical = Path(result["evaluation_path"])
    return canonical, recovery.read_json(canonical)


@pytest.mark.parametrize("primary", ["corrupt", "absent"])
def test_temporary_checkpoint_uses_historical_canonical_path(scratch, finalized, primary):
    canonical, original = finalized
    temp = canonical.with_suffix(".json.tmp")
    canonical.replace(temp)
    if primary == "corrupt":
        canonical.write_text("{", encoding="utf-8")
    forward = small_forward(scratch / "recovery")
    evidence = []
    (path, record, provenance), = recovery.select_checkpoints(forward, canonical.parent, evidence)
    assert provenance["source"] == str(temp)
    assert provenance["source_sha256"] == recovery.digest(temp)
    assert provenance["changed_fields"] == ["result.evaluation_path", "payload_sha256"]
    expected = deepcopy(original)
    expected["result"]["evaluation_path"] = str(path.resolve())
    expected["payload_sha256"] = forward._payload_hash(expected)
    assert record == expected
    assert recovery.read_json(temp) == original
    assert not path.exists()
    if primary == "corrupt":
        assert canonical.read_text() == "{"
        assert evidence[0]["disposition"] == "rejected"
        assert "malformed" in evidence[0]["reason"]
    else:
        assert not canonical.exists()

    recovery.atomic_json_retry(path, record)
    assert forward.evaluate([.5, .5])["cached"]


def test_more_complete_temporary_record_wins_and_wrong_config_is_rejected(scratch, finalized):
    canonical, original = finalized
    forward = small_forward(scratch / "recovery")
    temp = canonical.with_suffix(".json.tmp")
    for path, points in ((canonical, 2), (temp, 3)):
        record = deepcopy(original)
        del record["result"]
        record["frequencies_GHz"] = record["frequencies_GHz"][:points]
        record["point_diagnostics"] = record["point_diagnostics"][:points]
        forward._save_checkpoint(path, record)
    evidence = []
    (_, moved, provenance), = recovery.select_checkpoints(forward, canonical.parent, evidence)
    assert len(moved["frequencies_GHz"]) == 3
    assert provenance["source"] == str(temp)
    assert provenance["historical_payload_sha256"] == provenance["recovery_payload_sha256"]
    assert provenance["changed_fields"] == []

    forward.config["full_path_step"] = .42
    evidence.clear()
    with pytest.raises(RuntimeError, match="No usable checkpoint"):
        recovery.select_checkpoints(forward, canonical.parent, evidence)
    assert [row["disposition"] for row in evidence] == ["rejected", "rejected"]


def test_base_evaluate_calls_recovery_retry_writer(scratch, monkeypatch):
    forward = small_forward(scratch)
    seen = []

    def record_write(path, record):
        assert record["payload_sha256"] == forward._payload_hash(record)
        seen.append(len(record["frequencies_GHz"]))
        recovery.atomic_json_retry(path, record)

    monkeypatch.setattr(recovery.recovery_forward, "atomic_json_retry", record_write)
    result = forward.evaluate([.5, .5])
    assert seen == [0, 1, 2, 3, 4, 5, 5]
    assert forward.evaluate([.5, .5])["cached"]
    assert result["cached"] is False


def test_shared_lock_blocks_second_output_and_releases_after_exception(scratch, monkeypatch):
    lock = scratch / "shared" / "case.lock"
    one, two = scratch / "run_one", scratch / "run_two"
    monkeypatch.setattr(recovery, "LOCK_PATH", lock)

    def fake_recover(output, manifest):
        assert output == one
        monkeypatch.setattr(sys, "argv", ["runner", "--run", "--output", str(two)])
        with pytest.raises(RuntimeError, match="worker lock unavailable"):
            recovery.main()
        raise RuntimeError("stop first worker")

    monkeypatch.setattr(recovery, "recover", fake_recover)
    monkeypatch.setattr(sys, "argv", ["runner", "--run", "--output", str(one)])
    with pytest.raises(RuntimeError, match="stop first worker"):
        recovery.main()
    assert one.is_dir()
    assert not two.exists()
    with recovery.case_lock(lock):
        assert lock.exists()


def test_source_changes_during_recovery_fail_the_result(scratch, monkeypatch):
    evidence = scratch / "protected.json"
    evidence.write_text("original", encoding="utf-8")
    directory = scratch / "output"
    directory.mkdir()
    manifest = recovery.new_manifest()
    original_hash = recovery.digest(evidence)

    class FakeForward:
        def evaluate(self, x, cutoff):
            return {"cutoff": cutoff}

    def fake_prepare(output, metadata, deadline):
        metadata["historical_case_elapsed_seconds"] = 1
        metadata["historical_protected_hashes"] = {str(evidence): original_hash}
        return FakeForward(), recovery.np.array([1, 2]), [0.5, 0.5], []

    def fake_assess(*args, **kwargs):
        evidence.write_text("mutated", encoding="utf-8")
        return {"matches_at_M25": True, "passes_empirical_refinement_guard": True}

    monkeypatch.setattr(recovery, "prepare", fake_prepare)
    monkeypatch.setattr(recovery, "source_changes", lambda data: {
        "historical_protected_hashes": recovery.changed_files(data["historical_protected_hashes"]),
    })
    monkeypatch.setattr(recovery, "solve_edges", lambda *a, **kw: {"x": [.5, .5], "matched": True})
    monkeypatch.setattr(recovery, "assess_edges", fake_assess)
    monkeypatch.setattr(recovery, "summarize_spectrum", lambda record: record)

    with pytest.raises(RuntimeError, match="source integrity"):
        recovery.recover(directory, manifest)
    saved = recovery.read_json(directory / "manifest.json")
    assert saved["status"] == "failed"
    assert saved["success"] is False
    assert saved["changed_sources"]["historical_protected_hashes"] == [str(evidence)]
    assert not (directory / "result.json").exists()
    assert recovery.read_json(directory / "failure.json")["success"] is False
