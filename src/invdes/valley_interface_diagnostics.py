"""Width and basis diagnostics for the separate valley-interface experiment.

All distances are measured in units of the longitudinal lattice constant a.
The magnetic profile is |Hz|^2 integrated over x, not total electromagnetic
energy. No acceptance threshold is applied here, and the v1 narrow-strip
fractions are retained unchanged as diagnostics.
"""
from __future__ import annotations

import numpy as np

from invdes.valley_interface import magnetic_profile


def _indices_and_vectors(indices, vectors, *, columns=False):
    ids = np.asarray(indices)
    if (ids.ndim != 2 or ids.shape[1] != 2 or len(ids) == 0
            or not np.isfinite(ids).all() or not np.equal(ids, np.rint(ids)).all()):
        raise ValueError("Expected a nonempty array of integer Fourier indices")
    ids = ids.astype(np.int64)
    if len(np.unique(ids, axis=0)) != len(ids):
        raise ValueError("Fourier indices must be unique")
    vectors = np.asarray(vectors, dtype=np.complex128)
    if columns and vectors.ndim == 1:
        vectors = vectors[:, None]
    required_ndim = 2 if columns else 1
    if (vectors.ndim != required_ndim or vectors.shape[0] != len(ids)
            or not np.isfinite(vectors).all()):
        raise ValueError("Expected finite Fourier vectors with matching length")
    norm = np.linalg.norm(vectors, axis=0)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("Fourier vectors must have finite nonzero norm")
    return ids, vectors / norm


def _height(N):
    if not isinstance(N, (int, np.integer)) or isinstance(N, bool) or N < 1:
        raise ValueError("N must be a positive integer")
    return float(N * np.sqrt(3.0))


def profile_diagnostics(indices, vectors, N, grid=4096):
    """Return one serializable diagnostic dictionary per Fourier-vector column.

    Wall 0 is at y=0 and wall 1 at Ly/2. Their basins are the points nearest
    each wall, with half-weight at a tie. Dominant-wall selection uses total
    basin probability, not the v1 ±0.5a strip. This matters for broad modes.

    Core density is averaged over |d|<=a. Each remote region has width a and
    is centered at signed distance +/-Ly/4 from the dominant wall. Averaging
    accounts for the actual number of grid samples in each mask. N>=4 keeps
    the remote regions disjoint from the core; an even N matches the frozen
    two-domain geometry.
    """
    height = _height(N)
    if N < 4 or N % 2:
        raise ValueError("Two-wall diagnostics require even N>=4")
    if not isinstance(grid, (int, np.integer)) or grid < 4 or grid % 4:
        raise ValueError("Profile grid must be a positive multiple of four")
    ids, vectors = _indices_and_vectors(indices, vectors, columns=True)
    yy, weights, wall0, wall1 = magnetic_profile(ids, vectors, N, grid=grid, halfwidth_a=.5)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite magnetic profile")
    dy = height / grid
    d0 = (yy + height/2) % height - height/2
    boundary = np.isclose(abs(d0), height/4, rtol=0., atol=32*np.finfo(float).eps*height)
    ownership0 = (abs(d0) < height/4).astype(float)
    ownership0[boundary] = .5
    basin0 = ownership0 @ weights
    basin1 = (1-ownership0) @ weights
    result = []
    for i in range(vectors.shape[1]):
        w = weights[:, i]
        dominant = int(basin1[i] > basin0[i] + 32*np.finfo(float).eps)
        center = dominant * height/2
        distance = (yy - center + height/2) % height - height/2
        core = abs(distance) <= 1.
        left = abs(distance + height/4) <= .5
        right = abs(distance - height/4) <= .5
        if not all(np.any(mask) for mask in (core, left, right)):
            raise ValueError("Profile grid does not resolve fixed diagnostic windows")
        core_mean = float(w[core].mean()/dy)
        left_mean = float(w[left].mean()/dy)
        right_mean = float(w[right].mean()/dy)
        if core_mean <= 0 or not np.isfinite(core_mean):
            raise ValueError("Dominant-wall core has zero/nonfinite magnetic density")
        ratios = [left_mean/core_mean, right_mean/core_mean]
        result.append({
            "wall0_magnetic_fraction": float(wall0[i]),
            "wall1_magnetic_fraction": float(wall1[i]),
            "combined_wall_fraction": float(wall0[i]+wall1[i]),
            "dominant_wall": dominant,
            "wall0_basin_fraction": float(basin0[i]),
            "wall1_basin_fraction": float(basin1[i]),
            "owned_wall_basin_fraction": float((basin0 if dominant == 0 else basin1)[i]),
            "effective_width_a": float(dy/np.dot(w, w)),
            "cumulative_wall_fraction": {
                f"{radius:g}": float(w[abs(distance) <= radius].sum())
                for radius in (.5, 1., 1.5, 2.)
            },
            "core_mean_density_per_a": core_mean,
            "remote_left_mean_density_per_a": left_mean,
            "remote_right_mean_density_per_a": right_mean,
            "remote_core_density_ratio_left": float(ratios[0]),
            "remote_core_density_ratio_right": float(ratios[1]),
            "remote_core_density_ratio_max": float(max(ratios)),
            "profile_bin_width_a": float(4*dy),
            "y_over_a": yy[::4].tolist(),
            "magnetic_probability_per_bin": w.reshape(-1, 4).sum(axis=1).tolist(),
        })
    return result


def local_field_signature(indices, vector, N, wall, halfwidth=1.5, nx=48, ny=129):
    """Normalized complex periodic Hz field on a fixed physical local window.

    x spans one period [0,a); signed wall-centered y spans [-halfwidth*a,
    +halfwidth*a]. The trapezoidal y endpoint weights are included before
    flattening and normalization. Both comparisons must use identical nx, ny
    and halfwidth. The factor 1/sqrt(a*Ly) cancels in window normalization.
    No Bloch exp(ikx*x) factor is included: this is the periodic field, suitable
    for same-k width/basis comparisons and periodic-part band tracking.
    """
    height = _height(N)
    if wall not in (0, 1) or not np.isfinite(halfwidth) or halfwidth <= 0:
        raise ValueError("Require wall 0/1 and a positive finite halfwidth")
    if (not isinstance(nx, (int, np.integer)) or not isinstance(ny, (int, np.integer))
            or nx < 2 or ny < 2):
        raise ValueError("Field grids must have at least two points")
    ids, vector = _indices_and_vectors(indices, vector)
    if nx <= 2*max(abs(ids[:, 0])) or ny-1 <= 4*halfwidth*max(abs(ids[:, 1]))/height:
        raise ValueError("Local field grid aliases retained Fourier modes")
    mm, mi = np.unique(ids[:, 0], return_inverse=True)
    nn, ni = np.unique(ids[:, 1], return_inverse=True)
    coefficients = np.zeros((len(mm), len(nn)), dtype=np.complex128)
    coefficients[mi, ni] = vector
    xx = np.arange(nx)/nx
    yy = np.linspace(-halfwidth, halfwidth, ny) + wall*height/2
    expx = np.exp(2j*np.pi*np.outer(xx, mm))
    expy = np.exp(2j*np.pi*np.outer(nn/height, yy))
    field = (expx @ coefficients) @ expy
    field[:, [0, -1]] *= np.sqrt(.5)
    flat = field.ravel()
    norm = np.linalg.norm(flat)
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("Local field has zero/nonfinite norm")
    return flat/norm


def coefficient_overlap(ids1, v1, ids2, v2):
    """Squared normalized overlap after zero padding to the union of indices.

    The caller MUST ensure both bases represent the same physical reciprocal
    vectors (in particular the same N). Equal integer labels at different N
    do not denote equal Gy and cannot be compared with this function. Norms
    use the entire vector, including coefficients outside the intersection.
    """
    ids1, v1 = _indices_and_vectors(ids1, v1)
    ids2, v2 = _indices_and_vectors(ids2, v2)
    second = {tuple(pair): i for i, pair in enumerate(ids2)}
    shared = [(i, second[tuple(pair)]) for i, pair in enumerate(ids1) if tuple(pair) in second]
    if not shared:
        return 0.
    first_indices, second_indices = np.asarray(shared, dtype=int).T
    overlap = abs(np.vdot(v1[first_indices], v2[second_indices]))**2
    return float(np.clip(overlap, 0., 1.))
