"""Both active sampled edge derivatives for the fixed-projector PWE evaluator."""
from time import perf_counter

import numpy as np

from audit_pure_pwe import eta_matrix, reciprocal_basis, reciprocal_indices
from audit_pwe_sensitivity import modes
from invdes.interface_pwe import energy_factorized_impermittivity
from invdes.inverse.edge_target import edges
from invdes.inverse.quadrature_forward import assess_gradient_reliability
from invdes.pwe_sensitivity import eta_derivative, energy_eigenvalue_derivative, frequency_derivative
from invdes.radial_projector_quadrature import projector_matrices


class EdgeJacobian:
    def __init__(self, forward):
        self.forward = forward
        self.cutoff = forward.config["search_cutoff"]
        self.a = forward.config["a_um"]
        self.ids = reciprocal_indices(self.cutoff)
        self.g = self.ids @ reciprocal_basis(self.a * 1e-6)
        self.identity = np.eye(len(self.ids))

    def fixed_modes(self, x, indices):
        forward = self.forward
        forward.deadline_check()
        started = perf_counter()
        sides = forward.sides_from_x(x)
        eta = eta_matrix(self.ids, self.a, sides, forward.config["material_arc_order"])
        if self.cutoff not in forward._projectors:
            forward._projectors[self.cutoff] = projector_matrices(
                self.ids, self.a, forward.config["projector_quadrature_order"],
            )
        projectors = forward._projectors[self.cutoff]
        epsilon = 10 * self.identity - 9 * eta
        tensor = energy_factorized_impermittivity(eta, epsilon, projectors)
        assembly = perf_counter() - started
        ks = forward.ks[indices]
        forward.deadline_check()
        started = perf_counter()
        frequencies, eigenpairs, residuals, separations = modes(self.g, ks, tensor)
        elapsed = perf_counter() - started
        if (not np.isfinite(frequencies).all() or not np.isfinite(separations).all()
                or not np.isfinite(residuals).all() or max(residuals) > 1e-7):
            raise ValueError("Invalid active-edge eigenpairs or residuals")
        timing = {"assembly_seconds": assembly, "two_k_eigensolve_seconds": elapsed}
        return frequencies, eigenpairs, residuals, separations, (eta, epsilon, projectors, ks, sides), timing

    def fixed_edges(self, x, indices):
        frequencies, _, residuals, separations, _, timing = self.fixed_modes(x, indices)
        return {"edges_GHz": frequencies.diagonal().tolist(),
                "frequencies_at_active_k_GHz": frequencies.tolist(),
                "relative_eigenpair_residuals": residuals,
                "active_mode_relative_separations": separations.diagonal().tolist(),
                "timing": timing}

    def __call__(self, result):
        forward = self.forward
        x = np.asarray(result["normalized_x"], dtype=float)
        if (result["cutoff"] != self.cutoff or result["scientific_fingerprint"] != forward.fingerprint
                or result["identity_hash"] != forward._identity_hash(forward._identity(x, self.cutoff))
                or result["path_parameters"] != forward.parameters.tolist()
                or result["sides_um"] != forward.sides_from_x(x).tolist()):
            raise ValueError("Analytic Jacobian requires an identity-matched full search-cutoff result")
        response = edges(result)
        path_frequencies = np.asarray(result["frequencies_GHz"], dtype=float)
        if path_frequencies.shape != (len(forward.ks), 2):
            raise ValueError("Analytic Jacobian requires the complete sampled path")
        indices = [int(np.argmax(path_frequencies[:, 0])), int(np.argmin(path_frequencies[:, 1]))]
        margins = [float(np.sort(path_frequencies[:, 0])[-1] - np.sort(path_frequencies[:, 0])[-2]),
                   float(np.sort(path_frequencies[:, 1])[1] - np.sort(path_frequencies[:, 1])[0])]
        checks = result["checks"]
        if (indices != checks["edge_indices"] or margins != checks["edge_uniqueness_margins_GHz"]
                or result["gap_GHz"] != float(response[1] - response[0])):
            raise ValueError("Archived active-edge diagnostics disagree with the full path")
        saved_separations = np.asarray(checks["active_mode_relative_separations"], dtype=float)
        if (saved_separations.shape != (2,) or not np.isfinite(saved_separations).all()
                or np.any(saved_separations < 0)):
            raise ValueError("Malformed saved active mode separations")
        gap_gradient = np.asarray(result["gradient_GHz_per_um"], dtype=float)
        if gap_gradient.shape != (2,) or not np.isfinite(gap_gradient).all():
            raise ValueError("Nonfinite or malformed saved gap gradient")

        fresh, pairs, residuals, separations, material, timing = self.fixed_modes(x, indices)
        frequency_error = float(np.max(np.abs(fresh - path_frequencies[indices])))
        if frequency_error > 1e-5:
            raise ValueError("Fresh active-edge modes disagree with the full path")
        eta, epsilon, projectors, ks, sides = material
        forward.deadline_check()
        started = perf_counter()
        b = np.linalg.solve(epsilon, self.identity)
        delta = eta - b
        physical = np.empty((2, 2))
        for axis in range(2):
            forward.deadline_check()
            deta = eta_derivative(self.ids, self.a, sides, axis, forward.config["material_arc_order"])
            for edge, (k, (values, vectors)) in enumerate(zip(ks, pairs)):
                derivative = energy_eigenvalue_derivative(self.g, k, vectors, b, delta, projectors, deta)
                physical[edge, axis] = frequency_derivative(values, derivative)[edge]
        normalized = physical * forward.width
        timing["derivative_seconds"] = perf_counter() - started
        if not np.isfinite(normalized).all():
            raise ValueError("Nonfinite analytic edge Jacobian")
        gap_error = np.abs((physical[1] - physical[0]) - gap_gradient)
        active_separations = separations.diagonal()
        conservative_separations = np.minimum(active_separations, saved_separations)
        mode_floor = forward.config["near_degenerate_relative_separation"]
        margin_floor = forward.config["near_tied_edge_tolerance_GHz"]
        # The derivative inside a near-degenerate eigenspace can depend on the chosen basis.
        if np.all(conservative_separations > mode_floor) and not np.allclose(
            physical[1] - physical[0], gap_gradient, rtol=1e-6, atol=1e-7,
        ):
            raise ValueError("Analytic row difference disagrees with the saved gap gradient")
        reliable = assess_gradient_reliability(
            conservative_separations,
            margins, physical[1] - physical[0], mode_floor, margin_floor,
        )
        return {
            "reliable": reliable["gradient_reliable"], "reasons": reliable["reasons"],
            "edge_indices": indices, "edge_uniqueness_margins_GHz": margins,
            "active_mode_relative_separations": active_separations.tolist(),
            "relative_eigenpair_residuals": residuals, "active_mode_max_error_GHz": frequency_error,
            "gap_gradient_absolute_error_GHz_per_um": gap_error.tolist(),
            "jacobian_GHz_per_um": physical.tolist(),
            "jacobian_GHz_per_normalized_x": normalized.tolist(), "timing": timing,
        }
