import errno
import json
import os

import pytest

from invdes.inverse.recovery_io import atomic_json_retry, checkpoint_candidates, checkpoint_sources


def test_atomic_json_retry_uses_unique_temp_and_retries_sharing_error(tmp_path, monkeypatch):
    import invdes.inverse.recovery_io as io
    real_replace = io.os.replace
    seen = []
    def flaky(src, dst):
        seen.append(str(src))
        if len(seen) == 1:
            exc = PermissionError("sharing violation")
            exc.winerror = 32
            raise exc
        return real_replace(src, dst)
    monkeypatch.setattr(io.os, "replace", flaky)
    monkeypatch.setattr(io.time, "sleep", lambda _: None)
    target = tmp_path / "record.json"
    atomic_json_retry(target, {"ok": True}, attempts=2)
    assert json.loads(target.read_text()) == {"ok": True}
    assert len(seen) == 2 and seen[0] == seen[1]
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_json_exhaustion_preserves_destination_and_recovery_temp(tmp_path, monkeypatch):
    import invdes.inverse.recovery_io as io
    calls = []
    target = tmp_path / "x.json"
    target.write_text('{"old":true}', encoding="utf-8")
    def sharing_denied(src, dst):
        calls.append((src, dst))
        exc = PermissionError("sharing violation")
        exc.winerror = 5
        raise exc
    monkeypatch.setattr(io.os, "replace", sharing_denied)
    monkeypatch.setattr(io.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError) as caught:
        atomic_json_retry(target, {"new": "retained"}, attempts=3, delay_seconds=0)
    assert len(calls) == 3
    assert target.read_text(encoding="utf-8") == '{"old":true}'
    recovery = caught.value.recovery_temp_path
    assert json.loads(open(recovery, encoding="utf-8").read()) == {"new": "retained"}


def test_atomic_json_permanent_error_preserves_temp_without_retry(tmp_path, monkeypatch):
    import invdes.inverse.recovery_io as io
    calls = []
    target = tmp_path / "x.json"
    target.write_text('{"old":1}', encoding="utf-8")
    def denied(src, dst):
        calls.append(1)
        raise OSError(errno.EINVAL, "bad path")
    monkeypatch.setattr(io.os, "replace", denied)
    with pytest.raises(OSError) as caught:
        atomic_json_retry(target, {"v": 1}, attempts=4)
    assert len(calls) == 1
    assert target.read_text(encoding="utf-8") == '{"old":1}'
    assert json.loads(open(caught.value.recovery_temp_path, encoding="utf-8").read()) == {"v": 1}


@pytest.mark.parametrize("kwargs", [
    {"attempts": 0}, {"attempts": -1}, {"attempts": True}, {"attempts": 1.5},
    {"delay_seconds": -0.1}, {"delay_seconds": float("inf")},
    {"delay_seconds": float("nan")}, {"delay_seconds": True},
])
def test_atomic_json_rejects_invalid_retry_parameters(tmp_path, kwargs):
    with pytest.raises(ValueError):
        atomic_json_retry(tmp_path / "x.json", {"v": 1}, **kwargs)


def test_checkpoint_candidates_preserve_original_and_read_temp(tmp_path):
    source = tmp_path / "one.json"
    source.write_text('{"version":1}', encoding="utf-8")
    source.with_suffix(".json.tmp").write_text('{"version":2}', encoding="utf-8")
    rows = checkpoint_candidates(source)
    assert [row[1]["version"] for row in rows] == [1, 2]
    assert source.read_text(encoding="utf-8") == '{"version":1}'


def test_checkpoint_candidates_uses_valid_temp_when_primary_is_corrupt(tmp_path):
    source = tmp_path / "broken.json"
    source.write_text("not-json", encoding="utf-8")
    source.with_suffix(".json.tmp").write_text('{"version":3}', encoding="utf-8")
    rows = checkpoint_candidates(source)
    assert rows == [(source.with_suffix(".json.tmp"), {"version": 3})]
    assert source.read_text(encoding="utf-8") == "not-json"


def test_checkpoint_sources_includes_orphan_temps_as_canonical_paths(tmp_path):
    normal = tmp_path / "normal.json"
    orphan = tmp_path / "orphan.json.tmp"
    normal.write_text("{}", encoding="utf-8")
    orphan.write_text("{}", encoding="utf-8")
    assert checkpoint_sources(tmp_path) == [normal, tmp_path / "orphan.json"]
    assert orphan.exists()
