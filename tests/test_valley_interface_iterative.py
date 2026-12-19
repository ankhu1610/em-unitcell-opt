"""Dense-vs-FFT and independent homogeneous controls for the new solver."""
from pathlib import Path
import json
import sys
import numpy as np
import pytest
from scipy.linalg import eigh

ROOT=Path(__file__).resolve().parents[1]
for p in (ROOT/"src",ROOT/"scripts"):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from invdes.valley_interface import basis,material_matrix
from invdes.valley_interface_iterative import FFTMaterial,solve_lowest,embed_vectors
from invdes.interface_pwe import C

A=242.5
SIDES=[166.38796184016422,97.11969872980856]


@pytest.mark.parametrize("N,R",[(2,2),(4,3)])
def test_exact_fft_material_and_hz_products(N,R):
    ids=basis(N,R);mat=FFTMaterial(ids,N,A,SIDES)
    eta=material_matrix(ids,N,A,SIDES)
    rng=np.random.default_rng(1234)
    x=rng.normal(size=(len(ids),5))+1j*rng.normal(size=(len(ids),5))
    assert np.allclose(mat.multiply(x),eta@x,atol=2e-13,rtol=2e-13)
    assert np.allclose(mat.multiply(x[:,0]),eta@x[:,0],atol=2e-13,rtol=2e-13)
    op,diag=mat.operator(.31,.021)
    q=ids/np.array([1.,N*np.sqrt(3)]);q+=[.31,.021]
    dense=eta*(q@q.T)
    assert np.allclose(op@x,dense@x,atol=2e-12,rtol=2e-13)
    assert np.allclose(diag,np.diag(dense).real,atol=1e-14)
    assert np.allclose(x.conj().T@(op@x),(x.conj().T@(op@x)).conj().T,atol=2e-11)


def test_iterative_low_modes_match_dense_and_nested_warm_start():
    N=2;ids=basis(N,3);mat=FFTMaterial(ids,N,A,SIDES)
    f,v,d=solve_lowest(mat,1/3,count=6,maxiter=400)
    eta=material_matrix(ids,N,A,SIDES)
    q=ids/np.array([1.,N*np.sqrt(3)]);q[:,0]+=1/3
    exact=C/(A*1e-6)/1e9*np.sqrt(eigh(eta*(q@q.T),subset_by_index=(0,5),eigvals_only=True))
    assert np.allclose(f,exact,atol=2e-7,rtol=1e-10)
    assert d["max_relative_eigenpair_residual"]<1e-7
    json.dumps(d,allow_nan=False)
    newids=basis(N,4)
    initial=embed_vectors(ids,v,newids)
    fine,_,_=solve_lowest(FFTMaterial(newids,N,A,SIDES),1/3,count=6,initial=initial,maxiter=500)
    assert np.all(fine<=f+1e-7)


def test_homogeneous_operator_and_eigenvalues():
    ids=basis(2,3);mat=FFTMaterial(ids,2,A,SIDES)
    mat.kernel_transform[:]=1/9
    mat.eta_zero=1/9
    f,_,d=solve_lowest(mat,.31,count=6,maxiter=100)
    q=ids/np.array([1.,2*np.sqrt(3)]);q[:,0]+=.31
    exact=np.sort(C/(A*1e-6)/1e9*np.linalg.norm(q,axis=1)/3)[:6]
    assert np.allclose(f,exact,atol=1e-8)
    assert d["max_relative_eigenpair_residual"]<1e-7


def test_nonconvergence_and_invalid_initial_are_not_accepted():
    ids=basis(2,3);mat=FFTMaterial(ids,2,A,SIDES)
    with pytest.raises(RuntimeError,match="convergence guard") as caught:
        solve_lowest(mat,.31,count=6,maxiter=1)
    assert caught.value.diagnostics["max_relative_eigenpair_residual"]>1e-7
    with pytest.raises(ValueError):solve_lowest(mat,.31,count=6,initial=np.ones((3,6)))
    with pytest.raises(ValueError):embed_vectors(ids,np.ones((len(ids),2)),basis(2,2))
