"""CPU-only numerical identities; no real study or CUDA work is launched."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from invdes.valley_bulk import plaquette_flux, BlochSolver, relative_difference
from invdes.interface_pwe import energy_factorized_impermittivity, hz_operator
from invdes.radial_projector_quadrature import projector_matrices
from audit_pure_pwe import eta_matrix, reciprocal_indices, reciprocal_basis


def smooth_spinor(n=13):
    x, y = np.meshgrid(np.linspace(-.4, .4, n), np.linspace(-.4, .4, n), indexing="ij")
    # A smooth lower eigenstate of a gapped two-level Dirac Hamiltonian.
    states = np.empty((n, n, 2), dtype=complex)
    for i in range(n):
        for j in range(n):
            _, vectors = np.linalg.eigh([[.6, x[i,j]-1j*y[i,j]], [x[i,j]+1j*y[i,j], -.6]])
            states[i,j] = vectors[:,0]
    return states


def test_plaquette_gauge_conjugation_orientation_and_refinement():
    u = smooth_spinor()
    base = plaquette_flux(u)
    rng = np.random.default_rng(0)
    gauged = plaquette_flux(u * np.exp(1j*rng.uniform(-np.pi, np.pi, u.shape[:2]))[...,None])
    np.testing.assert_allclose(base["plaquette_phase_radians"], gauged["plaquette_phase_radians"], atol=1e-14)
    assert abs(base["signed_flux_over_2pi"]) > .01
    assert plaquette_flux(u.conj())["signed_flux_over_2pi"] == pytest.approx(-base["signed_flux_over_2pi"])
    assert plaquette_flux(u[::-1, ::-1].conj())["signed_flux_over_2pi"] == pytest.approx(-base["signed_flux_over_2pi"])
    assert plaquette_flux(u[::-1])["signed_flux_over_2pi"] == pytest.approx(-base["signed_flux_over_2pi"])
    assert abs(plaquette_flux(u[::2, ::2])["signed_flux_over_2pi"]-base["signed_flux_over_2pi"]) < .001


def test_patch_rejects_zero_link_nonfinite_and_zero_state():
    u = np.ones((2,2,2), dtype=complex)
    u[1,0] = [1,-1]
    with pytest.raises(ValueError, match="overlap"):
        plaquette_flux(u)
    u[:] = np.nan
    with pytest.raises(ValueError, match="finite"):
        plaquette_flux(u)
    with pytest.raises(ValueError, match="Zero Bloch"):
        plaquette_flux(np.zeros((2,2,2)))


def test_dirac_flux_matches_analytic_solid_angle():
    # For H=x*sigma_x+y*sigma_y+m*sigma_z and the lower eigenstate,
    # the declared overlap-product convention integrates -m/(2*|d|^3).
    # A rectangular plane subtends 4*atan(Lx*Ly/(m*sqrt(m^2+Lx^2+Ly^2))).
    mass, half_width = .6, .4
    expected = -np.arctan(half_width**2 / (mass*np.sqrt(mass**2+2*half_width**2))) / np.pi
    measured = plaquette_flux(smooth_spinor(65))["signed_flux_over_2pi"]
    assert measured == pytest.approx(expected, abs=1e-5)


def test_swapped_clipped_triangles_are_exact_inversion_pair():
    ids, a = reciprocal_indices(2), 242.5
    sides = [166.38796184016422, 97.11969872980856]
    eta_a, eta_b = (eta_matrix(ids, a, s) for s in (sides, sides[::-1]))
    p = projector_matrices(ids, a, 32)
    assert relative_difference(eta_b, eta_a.conj()) < 1e-12
    assert max(relative_difference(t, t.conj()) for t in p) < 1e-12
    tensors = [energy_factorized_impermittivity(e, 10*np.eye(len(ids))-9*e, p) for e in (eta_a, eta_b)]
    assert max(relative_difference(b, a.conj()) for a,b in zip(*tensors)) < 1e-12
    g = ids @ reciprocal_basis(a*1e-6)
    k = np.array([.63,.07]) * 2*np.pi/(a*1e-6)
    operators = [hz_operator(g,k,t) for t in tensors]
    assert relative_difference(operators[1], operators[0].conj()) < 1e-12
    assert relative_difference(hz_operator(g,-k,tensors[0]), operators[0][::-1,::-1].conj()) < 1e-12
    limits = {"hermitian_relative_max":1e-12, "eigenpair_relative_residual_max":1e-7}
    fa, _, da = BlochSolver(g,tensors[0],limits).solve(k)
    fb, _, _ = BlochSolver(g,tensors[1],limits).solve(k)
    np.testing.assert_allclose(fa,fb,atol=1e-8,rtol=0)
    assert da["eigenpair_relative_residual"] < 1e-7
