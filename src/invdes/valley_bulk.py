"""Gauge-invariant Berry flux on an open, fixed-basis Bloch patch.

The sum returned here is a signed finite-patch flux, not a quantized Chern
number. The caller must establish isolated-band, basis and mesh convergence.
No BZ periodic links or Fourier-index shifts are silently introduced.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from invdes.interface_pwe import C, hz_operator


def plaquette_flux(states, min_overlap=0.2, max_phase=np.pi / 2):
    """States have shape (nx, ny, fixed Fourier basis size).

    The argument of Ux(i,j) Uy(i+1,j) Ux(i,j+1)* Uy(i,j)* gives
    an oriented x-then-y plaquette. Arbitrary vertex phases cancel exactly.
    """
    u = np.asarray(states, dtype=np.complex128)
    if u.ndim != 3 or min(u.shape[:2]) < 2 or not np.all(np.isfinite(u)):
        raise ValueError("Expected a finite, two-dimensional patch of vectors")
    norm = np.linalg.norm(u, axis=-1)
    if np.any(norm <= 0):
        raise ValueError("Zero Bloch vector")
    u = u / norm[..., None]
    ox = np.einsum("ijg,ijg->ij", u[:-1].conj(), u[1:])
    oy = np.einsum("ijg,ijg->ij", u[:, :-1].conj(), u[:, 1:])
    smallest = float(min(np.min(np.abs(ox)), np.min(np.abs(oy))))
    if smallest < min_overlap or smallest == 0:
        raise ValueError(f"Unresolved/zero neighbor overlap: {smallest}")
    ux, uy = ox / np.abs(ox), oy / np.abs(oy)
    phase = np.angle(ux[:, :-1] * uy[1:, :] * ux[:, 1:].conj() * uy[:-1, :].conj())
    largest = float(np.max(np.abs(phase)))
    if largest >= max_phase:
        raise ValueError(f"Unresolved plaquette phase: {largest}")
    return {
        "signed_flux_over_2pi": float(np.sum(phase) / (2 * np.pi)),
        "plaquette_phase_radians": phase.tolist(),
        "minimum_neighbor_overlap": smallest,
        "maximum_abs_plaquette_phase_radians": largest,
        "maximum_input_norm_error": float(np.max(np.abs(norm - 1))),
    }


class BlochSolver:
    """Checked first three bands and periodic Hz eigenvectors in complex128."""

    def __init__(self, g, tensor, thresholds, backend="cpu"):
        self.g = np.asarray(g, dtype=np.float64)
        self.tensor = tuple(np.asarray(t, dtype=np.complex128) for t in tensor)
        self.thresholds = thresholds
        self.backend = backend
        if backend == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable; no silent fallback")
            self.torch = torch
            self.g_device = torch.as_tensor(self.g, device="cuda")
            self.tensor_device = tuple(torch.as_tensor(t, device="cuda") for t in self.tensor)
        elif backend != "cpu":
            raise ValueError("backend must be cpu or cuda")

    def solve(self, k):
        t = self.thresholds
        if self.backend == "cuda":
            torch = self.torch
            with torch.no_grad():
                xy = self.g_device + torch.as_tensor(k, dtype=torch.float64, device="cuda")
                x, y = xy[:, 0], xy[:, 1]
                xx, xy, yx, yy = self.tensor_device
                matrix = (y[:, None]*xx*y[None, :] - y[:, None]*xy*x[None, :]
                          - x[:, None]*yx*y[None, :] + x[:, None]*yy*x[None, :])
                hermitian = float((torch.linalg.vector_norm(matrix-matrix.mH)
                                   / torch.linalg.vector_norm(matrix)).cpu())
                if hermitian > t["hermitian_relative_max"]:
                    raise ValueError(f"Non-Hermitian operator: {hermitian}")
                values, vectors = torch.linalg.eigh(matrix)
                values, vectors = values[:3], vectors[:, :3]
                residual = float(torch.max(torch.linalg.vector_norm(
                    matrix @ vectors - vectors * values, dim=0)
                    / torch.clamp(torch.abs(values), min=1.)).cpu())
                values, vectors = values.cpu().numpy(), vectors.cpu().numpy()
        else:
            matrix = hz_operator(self.g, k, self.tensor)
            hermitian = float(np.linalg.norm(matrix-matrix.conj().T) / np.linalg.norm(matrix))
            if hermitian > t["hermitian_relative_max"]:
                raise ValueError(f"Non-Hermitian operator: {hermitian}")
            values, vectors = eigh(matrix, subset_by_index=(0, 2), driver="evr")
            residual = float(np.max(np.linalg.norm(matrix @ vectors-vectors*values, axis=0)
                                    / np.maximum(np.abs(values), 1.)))
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("Non-positive/non-finite frequency away from Gamma")
        if residual > t["eigenpair_relative_residual_max"]:
            raise ValueError(f"Eigenpair residual: {residual}")
        separation = float((values[1]-values[0]) / max(abs(values[0]), abs(values[1])))
        # Equal-hole Dirac diagnostics use eigenvalues only and may be degenerate;
        # the patch caller enforces this separate isolated-band requirement.
        frequency = C * np.sqrt(values) / (2*np.pi*1e9)
        vectors /= np.linalg.norm(vectors, axis=0)
        return frequency, vectors, {
            "hermitian_relative": hermitian,
            "eigenpair_relative_residual": residual,
            "band_1_relative_eigenvalue_separation": separation,
        }


def relative_difference(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return float(np.linalg.norm(left-right) / max(np.linalg.norm(left), np.linalg.norm(right), 1e-300))
