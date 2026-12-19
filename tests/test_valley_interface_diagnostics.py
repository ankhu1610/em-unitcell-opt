"""CPU diagnostics checked against analytic extended and localized fields."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT/"src", ROOT/"scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from invdes.valley_interface_diagnostics import (
    profile_diagnostics, local_field_signature, coefficient_overlap,
)


@pytest.mark.parametrize("N", [4, 8])
def test_uniform_field_has_extensive_width_and_unit_remote_contrast(N):
    height = N*np.sqrt(3)
    row = profile_diagnostics([[0, 0]], [2+3j], N, grid=1024)[0]
    assert row["effective_width_a"] == pytest.approx(height)
    assert row["wall0_basin_fraction"] == pytest.approx(.5)
    assert row["wall1_basin_fraction"] == pytest.approx(.5)
    assert row["dominant_wall"] == 0
    assert row["remote_core_density_ratio_left"] == pytest.approx(1.)
    assert row["remote_core_density_ratio_right"] == pytest.approx(1.)
    assert sum(row["magnetic_probability_per_bin"]) == pytest.approx(1.)
    for radius, fraction in row["cumulative_wall_fraction"].items():
        assert fraction == pytest.approx(2*float(radius)/height, abs=2/1024)


def periodic_exponential(N, nmax=128, alpha=1.):
    """Exact Fourier coefficients of exp(-alpha*periodic_distance(y,0))."""
    height = N*np.sqrt(3)
    nn = np.arange(-nmax, nmax+1)
    q = 2*np.pi*nn/height
    v = 2*alpha*(1-(-1.)**nn*np.exp(-alpha*height/2))/(height*(alpha*alpha+q*q))
    return np.column_stack((np.zeros(len(nn), dtype=int), nn)), v


def test_localized_exponential_has_finite_width_and_decaying_remote_tails():
    rows = []
    for N in (4, 8, 12):
        ids, vector = periodic_exponential(N)
        row = profile_diagnostics(ids, vector, N)[0]
        rows.append(row)
        assert row["dominant_wall"] == 0
        assert row["effective_width_a"] == pytest.approx(2., abs=.02)
        assert row["owned_wall_basin_fraction"] > .95
        # A physically localized field need not meet the older narrow-strip
        # 65% criterion; this helper reports it without changing that gate.
        assert row["combined_wall_fraction"] < .65
        assert row["cumulative_wall_fraction"]["2"] > .97
    assert rows[2]["remote_core_density_ratio_max"] < rows[1]["remote_core_density_ratio_max"] < rows[0]["remote_core_density_ratio_max"]
    assert abs(rows[2]["effective_width_a"]-rows[1]["effective_width_a"]) < .01
    assert rows[2]["effective_width_a"]/(12*np.sqrt(3)) < rows[1]["effective_width_a"]/(8*np.sqrt(3))


def test_dominant_wall_uses_basin_not_peak_or_narrow_strip():
    N=8; height=N*np.sqrt(3); nn=np.arange(-128,129); q=2*np.pi*nn/height
    # Periodized Gaussians: broad wall-0 mode carries more integrated weight,
    # while the narrow wall-1 peak dominates the half-a strip fraction.
    vector=np.zeros(len(nn),complex)
    for weight,sigma,center in ((.7,2.,0.),(.3,.12,height/2)):
        amplitude=np.sqrt(weight/(np.sqrt(np.pi)*sigma))
        vector += amplitude*sigma*np.sqrt(2*np.pi)/height*np.exp(-.5*(q*sigma)**2)*np.exp(-1j*q*center)
    ids=np.column_stack((np.zeros(len(nn),dtype=int),nn))
    row=profile_diagnostics(ids,vector,N)[0]
    assert row["wall1_magnetic_fraction"]>row["wall0_magnetic_fraction"]
    assert row["wall0_basin_fraction"]>row["wall1_basin_fraction"]
    assert row["dominant_wall"]==0


def test_local_signature_matches_physical_harmonics_across_widths_and_phase():
    ids4=np.array([[0,0],[1,4],[-1,-4]])
    ids8=np.array([[0,0],[1,8],[-1,-8]])
    vector=np.array([1.,.4+.2j,.2-.3j])
    left=local_field_signature(ids4,vector,4,wall=0)
    right=local_field_signature(ids8,vector*np.exp(.73j),8,wall=0)
    assert np.linalg.norm(left)==pytest.approx(1.)
    assert abs(np.vdot(left,right))**2==pytest.approx(1.,abs=1e-13)
    # Keeping identical integer n when N changes changes physical Gy.
    wrong=local_field_signature(ids4,vector,8,wall=0)
    assert abs(np.vdot(left,wrong))**2<.95


def test_local_signature_is_wall_centered_and_global_phase_invariant():
    ids,vector=periodic_exponential(8,nmax=60)
    shifted=vector*np.exp(-1j*np.pi*ids[:,1])
    wall0=local_field_signature(ids,vector,8,wall=0)
    wall1=local_field_signature(ids,shifted*np.exp(.42j),8,wall=1)
    assert abs(np.vdot(wall0,wall1))**2==pytest.approx(1.,abs=1e-12)


def test_coefficient_padding_keeps_full_norm_and_handles_permutations():
    small=np.array([[0,0],[1,0]])
    large=np.array([[-1,0],[1,0],[0,0]])
    v=np.array([1+2j,.7-.2j])
    padded=np.array([0.,v[1],v[0]])*np.exp(.37j)
    assert coefficient_overlap(small,v,large,padded)==pytest.approx(1.)
    assert coefficient_overlap([[0,0]],[1.],small,[1.,1.])==pytest.approx(.5)
    assert coefficient_overlap([[0,0]],[1.],[[1,0]],[1.])==0.


def test_invalid_inputs_and_aliasing_are_rejected():
    with pytest.raises(ValueError,match="unique"):
        coefficient_overlap([[0,0],[0,0]],[1.,1.],[[0,0]],[1.])
    with pytest.raises(ValueError,match="nonzero"):
        profile_diagnostics([[0,0]],[0.],4)
    with pytest.raises(ValueError,match="integer Fourier"):
        profile_diagnostics([[0,.5]],[1.],4)
    with pytest.raises(ValueError,match="multiple of four"):
        profile_diagnostics([[0,0]],[1.],4,grid=1023)
    with pytest.raises(ValueError,match="even N"):
        profile_diagnostics([[0,0]],[1.],2)
    with pytest.raises(ValueError,match="aliases"):
        local_field_signature([[24,0]],[1.],4,0,nx=48)
    with pytest.raises(ValueError,match="aliases"):
        local_field_signature([[0,100]],[1.],4,0,ny=33)
