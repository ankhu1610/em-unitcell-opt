"""Separate conforming scalar-Hz plane-wave domain-wall feasibility solver.

Rectangular supercell, analytic boundary-integral material Fourier coefficients,
fixed reciprocal disk and real-space magnetic-intensity localization. The
historical interface-energy solver and its acceptance gates are not modified.
"""
import numpy as np
from scipy.linalg import eigh
from invdes.interface_pwe import C, _require_hermitian
from audit_pure_pwe import hole_ft


def sites(N, a, sides, domain_wall=True):
    if not isinstance(N, int) or N < 2 or N % 2:
        raise ValueError("N must be a positive even number of rectangular periods")
    sides = np.asarray(sides, dtype=float)
    if sides.shape != (2,) or not np.isfinite(sides).all() or min(sides) <= 0 or max(sides) >= a:
        raise ValueError("Require two positive sides smaller than a")
    height = np.sqrt(3)*a
    rows = []
    for j in range(N):
        pair = sides if not domain_wall or j < N//2 else sides[::-1]
        for x, y, up in ((a/2,height/6,True),(0,height/3,False),
                         (0,2*height/3,True),(a/2,5*height/6,False)):
            rows.append({"center": [x,y+j*height], "up": up,
                         "side": float(pair[1 if up else 0]),
                         "domain": "B" if domain_wall and j >= N//2 else "A"})
    return rows


def basis(N, cutoff):
    if not isinstance(cutoff, int) or cutoff < 1 or not isinstance(N, int) or N < 1:
        raise ValueError("Positive integer N/cutoff required")
    ny = int(np.ceil(cutoff*N*np.sqrt(3)))
    m,n = np.meshgrid(np.arange(-cutoff,cutoff+1),np.arange(-ny,ny+1),indexing="ij")
    mask = m*m+(n/(N*np.sqrt(3)))**2 <= cutoff*cutoff+1e-12
    return np.column_stack((m[mask],n[mask]))


def coefficients(differences, N, a, sides, order=64, domain_wall=True):
    diff = np.asarray(differences)
    if diff.ndim != 2 or diff.shape[1] != 2 or not np.isfinite(diff).all() or not np.equal(diff,np.rint(diff)).all():
        raise ValueError("Integer reciprocal differences required")
    height = N*np.sqrt(3)*a
    q = 2*np.pi*diff/np.array([a,height])
    holes = sites(N,a,sides,domain_wall)
    answer = np.zeros(len(q),dtype=np.complex128)
    # Only four distinct shape/orientation pairs, not one quadrature per site.
    for up in (False,True):
        for side in sorted(set(h["side"] for h in holes)):
            selected = [h["center"] for h in holes if h["up"] == up and h["side"] == side]
            if not selected:
                continue
            centers = np.asarray(selected)
            for start in range(0,len(q),1024):
                qq = q[start:start+1024]
                shape = hole_ft(qq,side,up,order)
                answer[start:start+1024] += shape*np.exp(-1j*(qq@centers.T)).sum(axis=1)/(a*height)
    answer *= 1-1/9
    answer[np.all(diff == 0,axis=1)] += 1/9
    return answer


def material_matrix(indices, N, a, sides, order=64, domain_wall=True):
    ids = np.asarray(indices,dtype=int)
    mx,ny = np.max(abs(ids),axis=0)*2
    m,n = np.meshgrid(np.arange(-mx,mx+1),np.arange(-ny,ny+1),indexing="ij")
    coeff = coefficients(np.column_stack((m.ravel(),n.ravel())),N,a,sides,order,domain_wall).reshape(m.shape)
    # Direct table lookup avoids sorting O(nplanes^2) differences.
    ix = ids[:,0,None]-ids[None,:,0]+mx
    iy = ids[:,1,None]-ids[None,:,1]+ny
    matrix = coeff[ix,iy]
    _require_hermitian(matrix,"supercell inverse permittivity")
    return matrix


def magnetic_profile(indices, vectors, N, grid=2048, halfwidth_a=.5):
    ids = np.asarray(indices,dtype=int)
    v = np.asarray(vectors,dtype=complex)
    if v.ndim == 1:
        v = v[:,None]
    if grid <= 2*max(abs(ids[:,1])) or v.shape[0] != len(ids):
        raise ValueError("Profile grid aliases retained Fourier modes or wrong vector size")
    mm = np.unique(ids[:,0])
    coeff = np.zeros((len(mm),grid,v.shape[1]),dtype=complex)
    coeff[np.searchsorted(mm,ids[:,0]),ids[:,1]%grid,:] = v
    amplitude = np.fft.ifft(coeff,axis=1)*grid
    intensity = (abs(amplitude)**2).sum(axis=0)
    weights = intensity/intensity.sum(axis=0)
    height_a = N*np.sqrt(3)
    yy = np.arange(grid)*height_a/grid
    d0 = np.minimum(yy,height_a-yy)
    d1 = abs(yy-height_a/2)
    wall0 = weights[d0 <= halfwidth_a].sum(axis=0)
    wall1 = weights[d1 <= halfwidth_a].sum(axis=0)
    return yy,weights,wall0,wall1


def solve(indices, eta, N, a, kx_fraction, window=(295.,355.), grid=2048, halfwidth_a=.5):
    # Dimensionless q=(k+G)*a/(2pi); frequencies are c/a*sqrt(eigenvalue).
    q = np.asarray(indices,dtype=float)/np.array([1.,N*np.sqrt(3)])
    q[:,0] += kx_fraction
    matrix = eta*(q@q.T)
    defect = _require_hermitian(matrix,"supercell Hz operator")
    scale = C/(a*1e-6)/1e9
    bounds = (np.asarray(window)/scale)**2
    values,vectors = eigh(matrix,subset_by_value=tuple(bounds),driver="evr",check_finite=False)
    if not len(values):
        return {"kx_fraction":kx_fraction,"frequencies_GHz":[],"modes":[],"hermitian_defect":defect},vectors
    residual = np.linalg.norm(matrix@vectors-vectors*values,axis=0)/abs(values)
    if max(residual) > 1e-7:
        raise ValueError("Supercell eigenpair residual exceeds fixed guard")
    yy,weights,wall0,wall1 = magnetic_profile(indices,vectors,N,grid,halfwidth_a)
    frequencies = scale*np.sqrt(values)
    modes = [{"frequency_GHz":float(f), "residual":float(residual[i]),
              "wall0_magnetic_fraction":float(wall0[i]),"wall1_magnetic_fraction":float(wall1[i]),
              "combined_wall_fraction":float(wall0[i]+wall1[i]),
              "y_over_a":yy[::4].tolist(),"magnetic_probability_per_bin":(weights[:,i].reshape(-1,4).sum(axis=1)).tolist()}
             for i,f in enumerate(frequencies)]
    return {"kx_fraction":kx_fraction,"frequencies_GHz":frequencies.tolist(),"modes":modes,
            "hermitian_defect":defect,"max_relative_eigenpair_residual":float(max(residual))},vectors


def uniform_sectors(indices, eta, N):
    """Exact primitive-translation sectors of the uniform rectangular cell."""
    ids = np.asarray(indices,dtype=int)
    labels = (ids[:,1]+N*ids[:,0]) % (2*N)
    off = labels[:,None] != labels[None,:]
    leakage = float(np.max(abs(eta[off]),initial=0.))
    if leakage > 1e-10:
        raise ValueError("Uniform cell violates primitive translation symmetry")
    return [np.flatnonzero(labels == s) for s in range(2*N)],leakage


def projected_bulk(indices, eta, N, a, kx_fraction, twists=17):
    """Sample projected bulk using exact folded sectors and transverse twists.

    Every sector has its own shifted primitive Fourier truncation. The union
    is exactly the uniform-supercell discretization, not an independently
    truncated primitive basis. The ky sweep remains a finite sample.
    """
    sectors,leakage = uniform_sectors(indices,eta,N)
    ids = np.asarray(indices,dtype=float)
    scale = C/(a*1e-6)/1e9
    rows = []
    for twist in np.linspace(-.5,.5,twists):
        q = ids/np.array([1.,N*np.sqrt(3)])
        q[:,0] += kx_fraction
        q[:,1] += twist/(N*np.sqrt(3))
        for s,ix in enumerate(sectors):
            block = eta[np.ix_(ix,ix)]*(q[ix]@q[ix].T)
            values = eigh(block,subset_by_index=(0,1),eigvals_only=True,check_finite=False)
            if not np.isfinite(values).all() or min(values) <= 0:
                raise ValueError("Nonpositive/nonfinite projected bulk eigenvalue")
            rows.append({"twist":float(twist),"sector":s,"frequencies_GHz":(scale*np.sqrt(values)).tolist()})
    f = np.array([row["frequencies_GHz"] for row in rows])
    lower,upper = float(f[:,0].max()),float(f[:,1].min())
    return {"kx_fraction":kx_fraction,"twists":twists,"sector_leakage":leakage,
            "lower_GHz":lower,"upper_GHz":upper,"signed_gap_GHz":upper-lower,"samples":rows}


def field_map(indices, vector, N, nx=96, ny=384):
    ids = np.asarray(indices,dtype=int)
    if nx <= 2*max(abs(ids[:,0])) or ny <= 2*max(abs(ids[:,1])):
        raise ValueError("Field grid aliases basis")
    coeff = np.zeros((nx,ny),dtype=complex)
    coeff[ids[:,0]%nx,ids[:,1]%ny] = vector
    intensity = abs(np.fft.ifft2(coeff)*(nx*ny))**2
    return {"x_over_a":(np.arange(nx)/nx).tolist(),
            "y_over_a":(np.arange(ny)*N*np.sqrt(3)/ny).tolist(),
            "relative_Hz_intensity":(intensity/intensity.max()).T.tolist()}
