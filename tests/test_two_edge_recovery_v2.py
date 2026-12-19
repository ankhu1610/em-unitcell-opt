"""Exercise Case1 recovery continuation without the full-cutoff solver."""
from pathlib import Path
import sys
from threading import Event, get_ident

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import recover_two_edge_case1_v2 as recovery
import two_edge_recovery_awake as awake


def test_awake_owner_thread_releases_on_body_failure():
    calls = []
    caller = get_ident()

    def request(flags):
        calls.append((flags, get_ident()))

    with pytest.raises(RuntimeError, match="stop job"):
        with awake.keep_awake(60, request):
            assert calls == [(0x80000003, calls[0][1])]
            assert calls[0][1] != caller
            raise RuntimeError("stop job")

    assert calls == [(0x80000003, calls[0][1]), (0x80000000, calls[0][1])]


def test_awake_releases_at_expiry_even_before_job_context_exits():
    released = Event()
    calls = []

    def request(flags):
        calls.append((flags, get_ident()))
        if flags == 0x80000000:
            released.set()

    with awake.keep_awake(0.01, request) as state:
        assert released.wait(2)
    assert state["acquired"] and state["released"] and state["expired"]
    assert state["acquired_at_utc"] <= state["expired_at_utc"] <= state["released_at_utc"]
    assert calls == [(0x80000003, calls[0][1]), (0x80000000, calls[0][1])]


def test_awake_activation_failure_prevents_job():
    def reject(flags):
        raise OSError("activation failed")

    with pytest.raises(OSError, match="activation failed"):
        with awake.keep_awake(1, reject):
            pytest.fail("job must not start")


def checkpoint(path, values, finalized=False, source="original"):
    record = {"frequencies_GHz": values, "point_diagnostics": [{"k_index": k} for k in range(len(values))]}
    if finalized:
        record["result"] = {"evaluation_path": str(path)}
    return path, record, {"source": source}


def test_merge_longer_and_finalized_ties_preserves_provenance(tmp_path):
    one, two, three = [tmp_path / name for name in ("one", "two", "three")]
    original = [checkpoint(one, [1]), checkpoint(two, [1, 2])]
    prior = [checkpoint(one, [1, 2], source="v1"),
             checkpoint(two, [1, 2], finalized=True, source="v1"),
             checkpoint(three, [1], finalized=True, source="v1")]
    assert recovery.merge_checkpoints(original, prior) == prior
    assert [row[2]["merge_disposition"] for row in original] == ["superseded", "superseded"]
    assert [row[2]["merge_disposition"] for row in prior] == ["selected", "selected", "selected"]
    with pytest.raises(ValueError, match="prefix disagrees"):
        recovery.merge_checkpoints(original, [checkpoint(one, [2, 3], source="v1")])


def test_prior_source_changes_including_additions_are_rejected(tmp_path, monkeypatch):
    prior = tmp_path / "prior"
    prior.mkdir()
    path = prior / "manifest.json"
    path.write_text("old")
    monkeypatch.setattr(recovery, "PRIOR", prior)
    monkeypatch.setattr(recovery.first, "source_changes", lambda manifest: {})
    manifest = {"prior_recovery_run_hashes": recovery.first.tree_hashes(prior),
                "prior_recovery_code_hashes": {}, "continuation_code_hashes": {}}
    recovery.verify_sources(manifest)
    assert manifest["source_hashes_unchanged"]
    added = prior / "new.json"
    added.write_text("new")
    path.write_text("changed")
    with pytest.raises(RuntimeError, match="source integrity"):
        recovery.verify_sources(manifest)
    assert not manifest["source_hashes_unchanged"]
    assert manifest["changed_sources"]["prior_recovery_run_hashes"] == [str(path), str(added)]


def test_recovery_records_body_and_release_errors(tmp_path, monkeypatch):
    def request(flags):
        if flags == awake.ES_CONTINUOUS:
            raise OSError("Windows release failed")

    def prepare(*args):
        raise ValueError("solver body failed")

    original_keep_awake = awake.keep_awake
    monkeypatch.setattr(awake, "keep_awake", lambda duration, **kw: original_keep_awake(duration, request, **kw))
    monkeypatch.setattr(recovery, "prepare", prepare)
    with pytest.raises(ValueError, match="solver body failed") as error:
        recovery.recover(tmp_path, recovery.new_manifest())

    assert any("Windows release failed" in note for note in error.value.__notes__)
    for filename in ("manifest.json", "failure.json"):
        saved = recovery.first.read_json(tmp_path / filename)
        assert saved["status"] == "failed" and saved["success"] is False
        assert saved["error"] == "solver body failed"
        assert "Windows release failed" in saved["traceback"]
        state = saved["awake_execution_state"]
        assert state["acquired"] and state["acquired_at_utc"]
        assert not state["released"] and state["released_at_utc"] is None
        assert not state["expired"]
        assert "Windows release failed" in state["release_error"]
    assert not (tmp_path / "result.json").exists()


def test_awake_release_failure_rejects_successful_body():
    def request(flags):
        if flags == awake.ES_CONTINUOUS:
            raise OSError("release failed")

    with pytest.raises(OSError, match="release failed"):
        with awake.keep_awake(60, request) as state:
            assert state["acquired"]
    assert state["release_error"] and not state["released"]
