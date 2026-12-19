"""Exact uniform-supercell sectors with economical primitive-coordinate FFTs.

This samples the SAME fixed rectangular-supercell basis as the interface.
Reindexing each invariant sector makes its Fourier grid compact; it does not
replace that sector by a new primitive reciprocal cutoff. No symmetry-related
k point is inferred from another solve.
"""
from __future__ import annotations

from functools import lru_cache
import time

import numpy as np
from scipy.fft import fftn,next_fast_len
from scipy.sparse.linalg import LinearOperator

from invdes.valley_interface import coefficients
from invdes.valley_interface_iterative import FFTMaterial,solve_lowest


@lru_cache(maxsize=48)
def _primitive_kernel(extent_x,extent_y,a,sides,order):
    shape=tuple(next_fast_len(2*int(d)+1) for d in (extent_x,extent_y))
    dm,dl=np.meshgrid(np.arange(-extent_x,extent_x+1),
                      np.arange(-extent_y,extent_y+1),indexing="ij")
    primitive=np.column_stack((dm.ravel(),dl.ravel()))
    # In an N=2 uniform rectangular cell, this is exactly the primitive G.
    rect=np.column_stack((primitive[:,0],2*(-primitive[:,0]+2*primitive[:,1])))
    value=coefficients(rect,2,a,sides,order,domain_wall=False)
    zero=float(value[np.all(primitive==0,axis=1)][0].real)
    kernel=np.zeros(shape,dtype=np.complex128)
    kernel[primitive[:,0]%shape[0],primitive[:,1]%shape[1]]=value
    return fftn(kernel,workers=1),zero


class PrimitiveSectorMaterial(FFTMaterial):
    """One exact sector, reindexed as primitive integers (m,l)."""

    def __init__(self,primitive_indices,a,sides,order=64):
        ids=np.asarray(primitive_indices)
        if (ids.ndim!=2 or ids.shape[1]!=2 or not len(ids)
                or not np.isfinite(ids).all() or not np.equal(ids,np.rint(ids)).all()
                or len(np.unique(ids,axis=0))!=len(ids)):
            raise ValueError("Unique primitive integer indices required")
        self.indices=ids.astype(int)
        # Only solve_lowest's default block count uses N; callers specify count.
        self.N,self.a,self.backend=2,float(a),"cpu"
        extent=np.ptp(self.indices,axis=0)
        self.kernel_transform,self.eta_zero=_primitive_kernel(int(extent[0]),int(extent[1]),
                                                              float(a),tuple(map(float,sides)),int(order))
        self.fft_shape=self.kernel_transform.shape
        self.positions=(self.indices[:,0]%self.fft_shape[0],self.indices[:,1]%self.fft_shape[1])
        self.matmat_calls=0
        self.convolution_seconds=0.

    def operator(self,kx_fraction,ky_fraction=0.):
        q=np.column_stack((self.indices[:,0],(-self.indices[:,0]+2*self.indices[:,1])/np.sqrt(3)))
        q+=np.array([kx_fraction,ky_fraction])
        def matmat(v):
            x=np.asarray(v,dtype=np.complex128)
            one=x.ndim==1
            if one:x=x[:,None]
            packed=np.concatenate((q[:,0,None]*x,q[:,1,None]*x),axis=1)
            eta=self.multiply(packed)
            answer=q[:,0,None]*eta[:,:x.shape[1]]+q[:,1,None]*eta[:,x.shape[1]:]
            return answer[:,0] if one else answer
        op=LinearOperator((len(q),len(q)),matvec=matmat,matmat=matmat,dtype=np.complex128)
        return op,self.eta_zero*np.sum(q*q,axis=1)


def sector_indices(indices,N):
    """Return original-row indices and exactly reindexed primitive subsets."""
    ids=np.asarray(indices,dtype=int)
    if N<1 or ids.ndim!=2 or ids.shape[1]!=2:raise ValueError("Invalid supercell indices")
    labels=(ids[:,1]+N*ids[:,0])%(2*N)
    sectors=[]
    for s in range(2*N):
        ix=np.flatnonzero(labels==s)
        numerator=ids[ix,1]+N*ids[ix,0]-s
        if np.any(numerator%(2*N)):raise RuntimeError("Sector reindexing is not integral")
        primitive=np.column_stack((ids[ix,0],numerator//(2*N)))
        sectors.append((ix,primitive))
    return sectors


def projected_bulk_iterative(indices,N,a,sides,kx_fraction,twists=17,
                             order=64,tol=1e-7,maxiter=800,seed=0,
                             nested_coarse_twists=None,backend="cpu"):
    """Independently solve every sector/twist, with within-sector warm starts.

    The optional nested coarse grid is extracted from the fine samples exactly;
    it does not create another interpolation or infer an uncomputed frequency.
    Returns the dense projected_bulk schema plus solver evidence.
    """
    if backend!="cpu":raise ValueError("Projected primitive-sector adapter currently supports CPU only")
    if not isinstance(twists,int) or twists<2:raise ValueError("At least two transverse samples required")
    if nested_coarse_twists is not None and (nested_coarse_twists<2 or (twists-1)%(nested_coarse_twists-1)):
        raise ValueError("Coarse transverse samples must be nested in the fine grid")
    started=time.perf_counter();rows=[];iterations=[];assembly_seconds=0.
    for s,(ix,primitive) in enumerate(sector_indices(indices,N)):
        if len(ix)<=10:raise ValueError("Sector too small for checked two-mode iterative solve")
        t=time.perf_counter();material=PrimitiveSectorMaterial(primitive,a,sides,order)
        assembly_seconds+=time.perf_counter()-t
        initial=None
        for j,twist in enumerate(np.linspace(-.5,.5,twists)):
            ky=(s+twist)/(N*np.sqrt(3))
            f,v,d=solve_lowest(material,kx_fraction,count=2,initial=initial,seed=seed,
                              tol=tol,maxiter=maxiter,ky_fraction=ky)
            initial=v
            iterations.append(d["iterations"])
            rows.append({"twist":float(twist),"twist_index":j,"sector":s,
                         "frequencies_GHz":f.tolist(),"nplanes":len(ix),
                         "max_relative_eigenpair_residual":d["max_relative_eigenpair_residual"],
                         "iterations":d["iterations"],"elapsed_seconds":d["elapsed_seconds"],
                         "warnings":d["warnings"]})
    rows.sort(key=lambda r:(r["twist_index"],r["sector"]))
    def bounds(sample):
        low=max(row["frequencies_GHz"][0] for row in sample)
        high=min(row["frequencies_GHz"][1] for row in sample)
        return {"lower_GHz":low,"upper_GHz":high,"signed_gap_GHz":high-low}
    result={"kx_fraction":kx_fraction,"twists":twists,**bounds(rows),"samples":rows,
            "method":"exact uniform-supercell sector reindexing + primitive-coordinate FFT/LOBPCG",
            "max_relative_eigenpair_residual":max(r["max_relative_eigenpair_residual"] for r in rows),
            "max_iterations":max(iterations),"total_iterations":sum(iterations),
            "assembly_seconds":assembly_seconds,"elapsed_seconds":time.perf_counter()-started,
            "sector_leakage":None,"sector_leakage_measured":False,
            "sector_mapping":"Exact primitive-translation selection; validated against full uniform matrix in CPU tests"}
    if nested_coarse_twists is not None:
        step=(twists-1)//(nested_coarse_twists-1)
        coarse=[r for r in rows if r["twist_index"]%step==0]
        result["nested_coarse"]={"kx_fraction":kx_fraction,"twists":nested_coarse_twists,**bounds(coarse)}
        result["nested_refinement_shift_GHz"]=max(abs(result[key]-result["nested_coarse"][key]) for key in ("lower_GHz","upper_GHz"))
    return result
