"""Cheap CPU gates for the new, separate supercell PWE diagnostic."""
from pathlib import Path
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
for folder in (ROOT/"src",ROOT/"scripts"):
    if str(folder) not in sys.path: sys.path.insert(0,str(folder))
from invdes.valley_interface import sites,basis,coefficients,material_matrix,magnetic_profile,solve,field_map,uniform_sectors,projected_bulk
from audit_pure_pwe import hole_ft
from invdes.interface_pwe import C


def test_rectangular_sites_and_partner():
    rows=sites(4,242.5,[166.38796184016422,97.11969872980856])
    assert len(rows)==16
    assert sum(r["domain"]=="A" for r in rows)==8
    assert rows[0]["side"]==rows[9]["side"]
    assert rows[1]["side"]==rows[8]["side"]
    assert max(r["center"][1] for r in rows)<4*np.sqrt(3)*242.5
    with pytest.raises(ValueError):sites(3,242.5,[160,100])


def test_nested_basis_and_inversion():
    left=set(map(tuple,basis(4,3)))
    right=set(map(tuple,basis(4,4)))
    assert left < right
    assert {(-m,-n) for m,n in right}==right


def test_coefficients_area_conjugacy_uniform_selection():
    a=242.5;sides=[166.38796184016422,97.11969872980856];N=4
    diffs=np.array([[0,0],[1,1],[1,4],[0,8],[2,0]])
    positive=coefficients(diffs,N,a,sides)
    negative=coefficients(-diffs,N,a,sides)
    assert np.allclose(positive,negative.conj(),atol=1e-13)
    holearea=sum(hole_ft(np.zeros((1,2)),s)[0].real for s in sides)
    assert positive[0].real == pytest.approx(1/9+8/9*holearea/(np.sqrt(3)/2*a*a))
    uniform=coefficients(diffs,N,a,sides,domain_wall=False)
    assert abs(uniform[1])<1e-13
    assert abs(uniform[2])>1e-5


def test_homogeneous_folded_spectrum_and_profiles():
    a=242.5;N=2;ids=basis(N,2);eta=np.eye(len(ids))/9
    row,v=solve(ids,eta,N,a,.31,window=(1,1600),grid=256)
    q=ids/np.array([1,N*np.sqrt(3)]);q[:,0]+=.31
    expected=np.sort(C/(a*1e-6)/1e9*np.linalg.norm(q,axis=1)/3)
    expected=expected[(expected>1)&(expected<=1600)]
    assert np.allclose(row["frequencies_GHz"],expected,atol=1e-9)
    assert row["max_relative_eigenpair_residual"]<1e-10
    unit=np.zeros(len(ids),complex);unit[len(ids)//2]=1
    _,weight,w0,w1=magnetic_profile(ids,unit,N,256,.5)
    assert np.allclose(weight,1/256)
    assert w0[0]+w1[0] == pytest.approx(2/(N*np.sqrt(3)),abs=.02)
    assert np.allclose(field_map(ids,unit,N)["relative_Hz_intensity"],1)


def test_material_hermitian_positive_and_cutoff_monotonicity():
    a=242.5;sides=[166.38796184016422,97.11969872980856]
    frequencies=[]
    for cutoff in (1,2):
        ids=basis(2,cutoff);eta=material_matrix(ids,2,a,sides)
        assert np.allclose(eta,eta.conj().T,atol=1e-14)
        assert np.linalg.eigvalsh(eta)[0]>=1/9-1e-12
        row,_=solve(ids,eta,2,a,.3,window=(1,700),grid=256)
        frequencies.append(np.array(row["frequencies_GHz"]))
    count=min(map(len,frequencies))
    assert np.all(frequencies[1][:count]<=frequencies[0][:count]+1e-9)


def test_uniform_sector_union_matches_full_operator():
    N=2;a=242.5;ids=basis(N,2)
    eta=material_matrix(ids,N,a,[166.38796184016422,97.11969872980856],domain_wall=False)
    sectors,leak=uniform_sectors(ids,eta,N)
    assert leak<1e-13
    q=ids/np.array([1,N*np.sqrt(3)]);q[:,0]+=.31
    matrix=eta*(q@q.T)
    full=np.linalg.eigvalsh(matrix)
    folded=np.sort(np.concatenate([np.linalg.eigvalsh(matrix[np.ix_(ix,ix)]) for ix in sectors]))
    assert np.allclose(full,folded,atol=1e-12)
    coarse=projected_bulk(ids,eta,N,a,.31,3)
    fine=projected_bulk(ids,eta,N,a,.31,5)
    assert fine["lower_GHz"]>=coarse["lower_GHz"]-1e-9
    assert fine["upper_GHz"]<=coarse["upper_GHz"]+1e-9
