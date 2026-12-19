"""Exact finite-basis scalar-Hz PWE products without a dense material matrix.

Analytic material Fourier coefficients are embedded in a padded circulant.
The retained output is the same Toeplitz/Galerkin product as the dense solver;
there is no real-space pixelization of the holes. LOBPCG solves its lowest
eigenpairs and every returned mode must satisfy a direct relative residual.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.fft import fftn, ifftn, next_fast_len
from scipy.sparse.linalg import LinearOperator, lobpcg

from invdes.interface_pwe import C
from invdes.valley_interface import coefficients


class FFTMaterial:
    """Complex128 material convolution on any unique finite integer G subset."""

    def __init__(self, indices, N, a, sides, order=64, domain_wall=True, backend="cpu"):
        ids = np.asarray(indices)
        if (ids.ndim != 2 or ids.shape[1] != 2 or not len(ids)
                or not np.isfinite(ids).all() or not np.equal(ids,np.rint(ids)).all()
                or len(np.unique(ids,axis=0)) != len(ids)):
            raise ValueError("Unique integer reciprocal indices required")
        if backend not in ("cpu","cuda"):
            raise ValueError("backend must be cpu or cuda")
        self.indices=ids.astype(int)
        self.N,self.a,self.backend=N,float(a),backend
        extent=np.ptp(self.indices,axis=0)
        self.fft_shape=tuple(next_fast_len(int(2*d+1)) for d in extent)
        dx,dy=np.meshgrid(np.arange(-extent[0],extent[0]+1),
                         np.arange(-extent[1],extent[1]+1),indexing="ij")
        diff=np.column_stack((dx.ravel(),dy.ravel()))
        values=coefficients(diff,N,a,sides,order,domain_wall)
        self.eta_zero=float(values[np.all(diff==0,axis=1)][0].real)
        kernel=np.zeros(self.fft_shape,dtype=np.complex128)
        kernel[diff[:,0]%self.fft_shape[0],diff[:,1]%self.fft_shape[1]]=values
        self.kernel_transform=fftn(kernel,workers=1)
        self.positions=(self.indices[:,0]%self.fft_shape[0],self.indices[:,1]%self.fft_shape[1])
        self.matmat_calls=0
        self.convolution_seconds=0.
        if backend=="cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            self.torch=torch
            self.device_kernel=torch.as_tensor(self.kernel_transform,device="cuda")
            self.device_positions=tuple(torch.as_tensor(p,device="cuda") for p in self.positions)

    def multiply(self, vectors):
        """Return eta@vectors, preserving a one-dimensional input shape."""
        start=time.perf_counter()
        x=np.asarray(vectors,dtype=np.complex128)
        squeezed=x.ndim==1
        if squeezed:x=x[:,None]
        if x.ndim!=2 or x.shape[0]!=len(self.indices) or not np.isfinite(x).all():
            raise ValueError("Finite vectors with one coefficient per retained G required")
        if self.backend=="cpu":
            grid=np.zeros(self.fft_shape+(x.shape[1],),dtype=np.complex128)
            grid[self.positions]=x
            transformed=fftn(grid,axes=(0,1),workers=1)
            transformed*=self.kernel_transform[:,:,None]
            answer=ifftn(transformed,axes=(0,1),workers=1)[self.positions]
        else:
            torch=self.torch
            with torch.no_grad():
                grid=torch.zeros(self.fft_shape+(x.shape[1],),dtype=torch.complex128,device="cuda")
                grid[self.device_positions]=torch.as_tensor(x,device="cuda")
                transformed=torch.fft.fftn(grid,dim=(0,1))*self.device_kernel[:,:,None]
                answer=torch.fft.ifftn(transformed,dim=(0,1))[self.device_positions].cpu().numpy()
        self.matmat_calls+=1
        self.convolution_seconds+=time.perf_counter()-start
        return answer[:,0] if squeezed else answer

    def operator(self,kx_fraction,ky_fraction=0.):
        """Dimensionless Hz operator; k fractions are in units 2pi/a."""
        q=self.indices.astype(float)/np.array([1.,self.N*np.sqrt(3)])
        q+=np.array([kx_fraction,ky_fraction])
        def matmat(v):
            x=np.asarray(v,dtype=np.complex128)
            one=x.ndim==1
            if one:x=x[:,None]
            # Batched x/y convolution needs only one forward/inverse FFT pair.
            packed=np.concatenate((q[:,0,None]*x,q[:,1,None]*x),axis=1)
            eta=self.multiply(packed)
            answer=q[:,0,None]*eta[:,:x.shape[1]]+q[:,1,None]*eta[:,x.shape[1]:]
            return answer[:,0] if one else answer
        operator=LinearOperator((len(q),len(q)),matvec=matmat,matmat=matmat,dtype=np.complex128)
        diagonal=self.eta_zero*np.sum(q*q,axis=1)
        return operator,diagonal


def embed_vectors(old_indices,vectors,new_indices):
    """Zero-extend a vector block into a nested basis of the SAME supercell."""
    old=np.asarray(old_indices,dtype=int);new=np.asarray(new_indices,dtype=int)
    v=np.asarray(vectors,dtype=np.complex128)
    if v.ndim!=2 or len(v)!=len(old):raise ValueError("Wrong vector shape")
    lookup={tuple(g):i for i,g in enumerate(new)}
    if any(tuple(g) not in lookup for g in old):raise ValueError("New basis is not a superset")
    out=np.zeros((len(new),v.shape[1]),dtype=np.complex128)
    out[[lookup[tuple(g)] for g in old]]=v
    return out


def solve_lowest(material,kx_fraction,count=None,initial=None,seed=0,
                 tol=1e-7,maxiter=800,ky_fraction=0.):
    """Checked lowest eigenpairs, returned as (GHz, vectors, diagnostics).

    The local seeded generator avoids importing Torch in the CPU branch.
    LOBPCG's absolute stopping tolerance is stricter than the requested final
    relative residual. Warnings and final residual history are retained.
    Convergence failure raises; it never silently accepts an approximate mode.
    """
    n=len(material.indices)
    count=2*material.N+4 if count is None else int(count)
    if count<1 or count>=n or 5*count>=n:
        raise ValueError("Require 1 <= count and 5*count < basis size for iterative solve")
    if not (0<tol<=1e-3) or maxiter<1:raise ValueError("Invalid solver tolerances")
    operator,diagonal=material.operator(kx_fraction,ky_fraction)
    if min(diagonal)<=0:raise ValueError("This solver requires a nonzero Bloch wavevector")
    rng=np.random.default_rng(seed)
    x=np.zeros((n,count),dtype=np.complex128)
    x[np.argsort(diagonal)[:count],np.arange(count)]=1.
    x+=1e-3*(rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape))
    if initial is not None:
        initial=np.asarray(initial,dtype=np.complex128)
        if initial.ndim!=2 or initial.shape[0]!=n or initial.shape[1]>count:
            raise ValueError("Initial block has wrong shape")
        if not np.isfinite(initial).all():raise ValueError("Nonfinite initial block")
        x[:,:initial.shape[1]]=initial
    x=np.linalg.qr(x,mode="reduced")[0]
    invdiag=1/diagonal
    def precondition(v):
        return invdiag[:,None]*v if v.ndim==2 else invdiag*v
    preconditioner=LinearOperator((n,n),matvec=precondition,matmat=precondition,dtype=np.complex128)
    # eta >= 1/9 supplies a nonzero lower bound for the smallest eigenvalue.
    lower_bound=float(min(diagonal)/material.eta_zero/9)
    absolute_tolerance=min(1e-10,tol*lower_bound*.2)
    started=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values,vectors,history=lobpcg(operator,x,M=preconditioner,largest=False,
                                    tol=absolute_tolerance,maxiter=maxiter,
                                    retResidualNormsHistory=True)
    order=np.argsort(values);values=values[order];vectors=vectors[:,order]
    applied=operator@vectors
    residual=np.linalg.norm(applied-vectors*values,axis=0)/np.abs(values)
    orthogonality=float(np.linalg.norm(vectors.conj().T@vectors-np.eye(count)))
    diagnostics={"method":"LOBPCG + exact circulant-embedded material convolution",
                 "backend":material.backend,"nplanes":n,"count":count,
                 "fft_shape":list(material.fft_shape),"iterations":max(0,len(history)-2),
                 "absolute_tolerance":absolute_tolerance,"relative_tolerance":tol,
                 "max_relative_eigenpair_residual":float(max(residual)),
                 "relative_eigenpair_residuals":residual.tolist(),
                 "orthogonality_defect":orthogonality,
                 "elapsed_seconds":time.perf_counter()-started,
                 "matmat_calls_cumulative":material.matmat_calls,
                 "convolution_seconds_cumulative":material.convolution_seconds,
                 "warnings":[str(w.message) for w in caught],
                 "final_absolute_residual_history":np.abs(np.asarray(history[-1])).tolist()}
    if (not np.isfinite(values).all() or min(values)<=0 or not np.isfinite(residual).all()
            or max(residual)>tol or orthogonality>1e-7):
        error=RuntimeError("Iterative PWE eigenpair convergence guard failed")
        error.diagnostics=diagnostics
        raise error
    frequency=C/(material.a*1e-6)/1e9*np.sqrt(values)
    return frequency,vectors,diagnostics
