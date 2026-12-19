"""Exercise the full A1 v2 audit payload using a small real PWE problem."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_two_edge_jacobian_v2 as audit


def test_actual_audit_serializes_all_stages_and_reuses_only_full_paths(monkeypatch):
    real_forward = audit.frozen.RecoveryQuadratureForward

    def cpu_forward(config, output, fingerprint, **kwargs):
        kwargs.pop("device", None)
        return real_forward(config, output, fingerprint, device="cpu", **kwargs)

    monkeypatch.setattr(audit.frozen, "RecoveryQuadratureForward", cpu_forward)
    monkeypatch.setattr(audit.v1, "INDICES", [4, 2])
    config = audit.frozen.read_json(audit.v1.CONFIG)
    config.update(search_cutoff=2, independent_check_cutoff=3, full_path_start=.37,
                  full_path_step=.41, full_path_count=5, projector_quadrature_order=32)
    with TemporaryDirectory(prefix="a") as scratch:
        archive = cpu_forward(config, Path(scratch) / "archive", "archived")
        verified = {}
        groups = []
        for i in range(4):
            x = np.array([.47 + .01 * i, .53])
            name = f"base{i}"
            verified[name] = archive.evaluate(x)
            probes = []
            for axis, delta in enumerate(np.eye(2) * audit.v1.STEPS[0]):
                probe = f"probe{i}_{axis}"
                verified[probe] = archive.evaluate(x + delta)
                probes.append({"axis": axis, "record": {"path": probe}})
            groups.append({"base": {"path": name}, "probes": probes})

        output = Path(scratch) / "result"
        stages = []
        write = audit.save_evidence

        def observe(path, value):
            write(path, value)
            saved = audit.frozen.read_json(path)
            if path.name == "fixed_k.json":
                stages.append((len(saved["archived"]), len(saved["derivative"])))
            else:
                stages.append(len(saved["negative_full_paths"]))

        monkeypatch.setattr(audit, "save_evidence", observe)
        manifest = {"checkpoint_fingerprint": "new"}
        result = audit.audit(output, manifest, config, groups, verified, lambda: None)
        assert result["passed"] is True
        assert stages == [(1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), 1, 2]
        fixed = audit.frozen.read_json(output / "fixed_k.json")
        for base in fixed["derivative"]:
            for step in base["fixed_k_central"]["estimates"]:
                for probe in step["probes"]:
                    assert probe["fixed_branch_reliable"] is True
                    assert isinstance(audit.v1.fixed_branch(probe["plus"], config), np.bool_)
        # The outer v1 executor uses this same strict writer on the result.
        audit.frozen.atomic_json_retry(output / "result.json", result)
        assert json.loads((output / "result.json").read_bytes()) == result
        negatives = result["first_base_global_central"]["negative_full_paths"]
        assert len(negatives) == 2
        assert all(not row["cached"] for row in negatives)
        repeated = audit.audit(output, manifest, config, groups, verified, lambda: None)
        assert all(row["cached"] for row in repeated["first_base_global_central"]["negative_full_paths"])
        assert len(list((output / "evaluations").glob("*.json"))) == 2


@pytest.mark.parametrize("value", [np.float32(np.nan), np.array([np.inf]), float("-inf"), object(),
                                    np.complex128(1j), {1: "not a string key"}])
def test_strict_json_rejects_unsupported_or_nonfinite_values(value):
    with pytest.raises((ValueError, TypeError)):
        audit.json_payload({"nested": [value]})
