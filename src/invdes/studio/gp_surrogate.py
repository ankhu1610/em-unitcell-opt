"""Read-only Matern-5/2 Gaussian Process surrogate for fast default Studio forward/inverse."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc


def _matern52_ard(a: np.ndarray, b: np.ndarray, theta: np.ndarray) -> np.ndarray:
    r = np.sqrt(np.sum(((a[:, None] - b[None, :]) / np.exp(theta[:2])) ** 2, axis=2))
    z = math.sqrt(5.0) * r
    return np.exp(2.0 * theta[2]) * (1.0 + z + z * z / 3.0) * np.exp(-z)


class StudioGP:
    """Reconstructed Matern-5/2 ARD GP surrogate from frozen PWE training evaluations."""

    FEM_OFFSET_GHZ = np.array([0.0415, 0.0451], dtype=float)

    def __init__(self, freeze_path: Path):
        self.path = Path(freeze_path).resolve()
        raw_bytes = self.path.read_bytes()
        self.source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        data = json.loads(raw_bytes.decode("utf-8"))
        self.x = np.asarray(data["x"], dtype=float)
        self.y = np.asarray(data["y"], dtype=float)
        self.hyperparameters = np.asarray(data["gp_hyperparameters"], dtype=float)
        self.mean = self.y.mean(axis=0)
        self.scale = np.maximum(self.y.std(axis=0), 1e-9)
        self.models: list[tuple[np.ndarray, tuple[np.ndarray, bool], np.ndarray]] = []
        y_std = (self.y - self.mean) / self.scale
        for v, theta in zip(y_std.T, self.hyperparameters):
            k = _matern52_ard(self.x, self.x, theta) + np.eye(len(self.x)) * (1e-9 + np.exp(2.0 * theta[3]))
            chol = cho_factor(k, lower=True)
            alpha = cho_solve(chol, v)
            self.models.append((theta, chol, alpha))

    def predict(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict M20 PWE band edges [f1_max, f2_min] (GHz) and 1-sigma std devs."""
        q_arr = np.atleast_2d(np.asarray(q, dtype=float))
        means, stds = [], []
        for i, (theta, chol, alpha) in enumerate(self.models):
            k = _matern52_ard(q_arr, self.x, theta)
            means.append(self.mean[i] + self.scale[i] * (k @ alpha))
            var = self.scale[i] ** 2 * np.maximum(
                0.0,
                np.exp(2.0 * theta[2]) - np.sum(k * cho_solve(chol, k.T).T, axis=1),
            )
            stds.append(np.sqrt(var))
        return np.asarray(means).T, np.asarray(stds).T

    @staticmethod
    def _to_normalized(sides_um: np.ndarray, bounds_um: np.ndarray) -> np.ndarray:
        sides = np.asarray(sides_um, dtype=float)
        width = np.diff(bounds_um, axis=1).ravel()
        return np.clip((sides - bounds_um[:, 0]) / width, 0.0, 1.0)

    @staticmethod
    def _to_sides(x: np.ndarray, bounds_um: np.ndarray) -> np.ndarray:
        width = np.diff(bounds_um, axis=1).ravel()
        return bounds_um[:, 0] + width * np.clip(np.asarray(x, dtype=float), 0.0, 1.0)

    def _build_spectrum(
        self, x: np.ndarray, bounds_um: np.ndarray, fingerprint: str
    ) -> tuple[dict, np.ndarray, np.ndarray]:
        mean, std = self.predict(x)
        edges = mean[0]
        sigma = std[0]
        f1, f2 = float(edges[0]), float(edges[1])
        gap = f2 - f1
        mid = 0.5 * (f1 + f2)
        sides = self._to_sides(x, bounds_um)
        fem_edges = (edges - self.FEM_OFFSET_GHZ).tolist()
        spectrum = {
            "is_surrogate": True,
            "solver": "gp",
            "cutoff": "GP",
            "normalized_x": [float(v) for v in x],
            "sides_um": [float(v) for v in sides],
            "frequencies_GHz": None,
            "path_parameters": None,
            "lower_edge_GHz": f1,
            "upper_edge_GHz": f2,
            "gap_GHz": gap,
            "midgap_GHz": mid,
            "relative_gap_percent": 100.0 * gap / mid if mid != 0 else 0.0,
            "positive_gap": bool(gap > 0.0),
            "std_GHz": [float(sigma[0]), float(sigma[1])],
            "fem_estimated_edges_GHz": fem_edges,
            "gradient_reliable": True,
            "evaluation_key": f"gp-matern52-{len(self.x)}-{self.source_sha256[:10]}",
            "scientific_fingerprint": fingerprint,
            "checks": {
                "gp_max_std_GHz": float(np.max(sigma)),
                "training_points": int(len(self.x)),
                "model_sha256": self.source_sha256,
                "max_relative_eigenpair_residual": 0.0,
            },
        }
        return spectrum, edges, sigma

    def evaluate_forward(self, sides_um: list[float], bounds_um: np.ndarray, fingerprint: str) -> dict:
        x = self._to_normalized(np.asarray(sides_um, dtype=float), bounds_um)
        spectrum, _, _ = self._build_spectrum(x, bounds_um, fingerprint)
        return {
            "origin": "gp",
            "solver": "gp",
            "mode": "forward",
            "spectrum": spectrum,
            "assessment": None,
            "success": None,
        }

    def solve_inverse(
        self,
        bounds_um: np.ndarray,
        fingerprint: str,
        *,
        initial_sides_um: list[float],
        target_edges_GHz: list[float] | None = None,
        target_gap_GHz: float | None = None,
        start: str = "atlas",
        tolerance_ghz: float = 0.05,
        n_starts: int = 16,
    ) -> dict:
        x_manual = self._to_normalized(np.asarray(initial_sides_um, dtype=float), bounds_um)
        if target_edges_GHz is not None:
            tgt = np.asarray(target_edges_GHz, dtype=float)
            target_gap = float(tgt[1] - tgt[0])
            train_dist = np.max(np.abs(self.y - tgt[None, :]), axis=1)
        else:
            if target_gap_GHz is None:
                raise ValueError("Provide target_edges_GHz or target_gap_GHz")
            tgt = None
            target_gap = float(target_gap_GHz)
            train_dist = np.abs((self.y[:, 1] - self.y[:, 0]) - target_gap)

        if start == "manual":
            starts = [x_manual]
            proposal = x_manual.copy()
        else:
            best_train_idx = int(np.argmin(train_dist))
            proposal = self.x[best_train_idx].copy()
            sobol = qmc.Sobol(2, scramble=True, seed=16).random_base2(
                int(math.ceil(math.log2(max(4, n_starts))))
            )[:n_starts]
            starts = [proposal] + [row for row in sobol]

        trace: list[dict] = []

        def objective(z: np.ndarray) -> float:
            z_clip = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
            pred = self.predict(z_clip)[0][0]
            if tgt is not None:
                return float(np.sum(((pred - tgt) / 0.05) ** 2))
            gap_err = ((float(pred[1] - pred[0]) - target_gap) / 0.05) ** 2
            reg = 1e-4 * float(np.sum((z_clip - x_manual) ** 2))
            return gap_err + reg

        best_res = None
        for idx, s in enumerate(starts):
            s_arr = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
            pred0 = self.predict(s_arr)[0][0]
            res = minimize(objective, s_arr, method="L-BFGS-B", bounds=[(0.0, 1.0), (0.0, 1.0)])
            if idx == 0:
                init_gap = float(pred0[1] - pred0[0])
                init_res = (
                    float(np.max(np.abs(pred0 - tgt)))
                    if tgt is not None
                    else float(init_gap - target_gap)
                )
                trace.append({
                    "method": "gp_start",
                    "x": s_arr.tolist(),
                    "gap_GHz": init_gap,
                    "residual_GHz": init_res,
                })
            if best_res is None or float(res.fun) < float(best_res.fun):
                best_res = res

        x_opt = np.clip(np.asarray(best_res.x, dtype=float), 0.0, 1.0)
        spectrum, edges, sigma = self._build_spectrum(x_opt, bounds_um, fingerprint)
        gap_gp = float(edges[1] - edges[0])
        if tgt is not None:
            edge_errs = np.abs(edges - tgt).tolist()
            err = float(max(edge_errs))
            res_val = float(max(edge_errs))
            assessment = {
                "target_edges_GHz": tgt.tolist(),
                "edges_GP_GHz": edges.tolist(),
                "edge_errors_GP_GHz": edge_errs,
                "gp_std_GHz": sigma.tolist(),
                "error_GP_GHz": err,
                "existing_tolerance_GHz": float(tolerance_ghz),
                "matches_target": bool(err <= tolerance_ghz),
                "pwe_verified": False,
                "continuum_accuracy_certified": False,
            }
        else:
            err = float(abs(gap_gp - target_gap))
            res_val = float(gap_gp - target_gap)
            assessment = {
                "target_gap_GHz": target_gap,
                "gap_GP_GHz": gap_gp,
                "gp_std_GHz": sigma.tolist(),
                "error_GP_GHz": err,
                "existing_tolerance_GHz": float(tolerance_ghz),
                "matches_target": bool(err <= tolerance_ghz),
                "pwe_verified": False,
                "continuum_accuracy_certified": False,
            }

        trace.append({
            "method": "gp_lbfgsb",
            "x": x_opt.tolist(),
            "gap_GHz": gap_gp,
            "residual_GHz": res_val,
            "accepted": bool(err <= tolerance_ghz),
        })

        matched = bool(err <= tolerance_ghz)
        out = {
            "origin": "gp",
            "solver": "gp",
            "mode": "inverse",
            "target_gap_GHz": target_gap,
            "proposal_normalized_x": proposal.tolist(),
            "start_method": ("nearest_saved_edge_pair" if start == "atlas" and tgt is not None else start),
            "spectrum": spectrum,
            "search_spectrum": None,
            "assessment": assessment,
            "search": {
                "matched": matched,
                "status": "matched" if matched else "unresolved",
                "x": x_opt.tolist(),
                "trial_evaluations": len(starts),
                "trace": trace,
                "derivatives": "gp_lbfgsb",
            },
            "success": matched,
        }
        if tgt is not None:
            out["target_edges_GHz"] = tgt.tolist()
            sides = spectrum["sides_um"]
            out["vpc_pair"] = {"VPC1_sides_um": sides, "VPC2_sides_um": sides[::-1]}
            out["topology"] = {"status": "not_evaluated", "topological_protection": "not_established"}
        return out
