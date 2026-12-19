"""Checkpoint persistence for the isolated two-edge recovery run."""
from invdes.inverse.quadrature_forward import QuadratureForward
from invdes.inverse.recovery_io import atomic_json_retry


class RecoveryQuadratureForward(QuadratureForward):
    """Use the frozen evaluator with bounded retries on checkpoint replacement."""

    @classmethod
    def _save_checkpoint(cls, path, record):
        record["payload_sha256"] = cls._payload_hash(record)
        atomic_json_retry(path, record)
