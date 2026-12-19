"""Exact sector folding and complete sample checks against dense PWE."""
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
for p in (ROOT/"src",ROOT/"scripts"):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from invdes.valley_interface import basis,material_matrix,projected_bulk
from invdes.valley_projected_bulk_iterative import PrimitiveSectorMaterial,sector_indices,projected_bulk_iterative

A=242.5
SIDES=[166.38796184016422,97.11969872980856]


def test_primitive_reindexing_preserves_every_block_operator():
    N=4;ids=basis(N,3);eta=material_matrix(ids,N,A,SIDES,domain_wall=False)
    seen=[];rng=np.random.default_rng(55)
    for s,(ix,primitive) in enumerate(sector_indices(ids,N)):
        seen.extend(ix)
        material=PrimitiveSectorMaterial(primitive,A,SIDES)
        q=ids[ix]/np.array([1.,N*np.sqrt(3)]);q+=[.31,.21/(N*np.sqrt(3))]
        operator,_=material.operator(.31,(s+.21)/(N*np.sqrt(3)))
        dense=eta[np.ix_(ix,ix)]*(q@q.T)
        x=rng.normal(size=(len(ix),3))+1j*rng.normal(size=(len(ix),3))
        assert np.allclose(operator@x,dense@x,atol=2e-12,rtol=2e-13)
    assert sorted(seen)==list(range(len(ids)))


@pytest.mark.parametrize("N,R",[(2,3),(4,4)])
def test_all_projected_samples_match_dense_and_coarse_subset(N,R):
    ids=basis(N,R);eta=material_matrix(ids,N,A,SIDES,domain_wall=False)
    expected=projected_bulk(ids,eta,N,A,.31,twists=5)
    actual=projected_bulk_iterative(ids,N,A,SIDES,.31,twists=5,nested_coarse_twists=3)
    assert actual["lower_GHz"]==pytest.approx(expected["lower_GHz"],abs=1e-7)
    assert actual["upper_GHz"]==pytest.approx(expected["upper_GHz"],abs=1e-7)
    assert len(actual["samples"])==2*N*5
    for left,right in zip(actual["samples"],expected["samples"]):
        assert (left["twist"],left["sector"])==(right["twist"],right["sector"])
        assert np.allclose(left["frequencies_GHz"],right["frequencies_GHz"],atol=1e-7,rtol=1e-10)
    coarse=projected_bulk(ids,eta,N,A,.31,twists=3)
    assert actual["nested_coarse"]["lower_GHz"]==pytest.approx(coarse["lower_GHz"],abs=1e-7)
    assert actual["nested_coarse"]["upper_GHz"]==pytest.approx(coarse["upper_GHz"],abs=1e-7)
    assert actual["max_relative_eigenpair_residual"]<1e-7


def test_reject_non_nested_transverse_grid():
    with pytest.raises(ValueError,match="nested"):
        projected_bulk_iterative(basis(2,3),2,A,SIDES,.31,twists=6,nested_coarse_twists=4)
