"""PACE engineering reference v0.1, not a novel method or acquisition simulator.
Arrays: z,y,x. Affines: voxel centers x,y,z -> shared patient LPS-mm.
No original files are modified. No automatic field-of-view or PSF inference.
"""
import itertools
import numpy as np
from scipy.ndimage import affine_transform
P=np.eye(3)[::-1]

def checked_affine(value):
    a=np.asarray(value,dtype=np.float64)
    if a.shape!=(4,4) or not np.isfinite(a).all():raise ValueError('Affine must be finite 4x4')
    if not np.allclose(a[3],[0,0,0,1],atol=1e-12,rtol=0):raise ValueError('Invalid homogeneous row')
    if np.linalg.cond(a[:3,:3])>1e10:raise ValueError('Singular or ill-conditioned spatial affine')
    return a

def checked_shape(value):
    a=np.asarray(value)
    if a.shape!=(3,) or not np.isfinite(a).all() or np.any(a<1) or np.any(a!=np.floor(a)):raise ValueError('Shape must be three positive integers')
    return tuple(int(x) for x in a)

def pullback(source_affine,target_affine):
    """Output zyx to input zyx; source/target must use the SAME patient frame."""
    t=np.linalg.solve(checked_affine(source_affine),checked_affine(target_affine))
    return P@t[:3,:3]@P,P@t[:3,3]

def grid_contract(source_shape,source_affine,target_shape,target_affine):
    src=checked_shape(source_shape);dst=checked_shape(target_shape)
    matrix,offset=pullback(source_affine,target_affine)
    corners=np.array(list(itertools.product(*[(0,n-1) for n in dst])),dtype=float)
    mapped=corners@matrix.T+offset
    inside=bool(np.all(mapped>=-1e-9) and np.all(mapped<=np.asarray(src)-1+1e-9))
    singular=np.linalg.svd(matrix,compute_uv=False)
    return matrix,offset,{'all_target_voxel_centers_inside_source':inside,'potential_input_lattice_reduction':bool(singular.max()>1+1e-9),'pullback_singular_values':singular.tolist(),'anti_aliasing_applied':False,'acquisition_simulation':False}

def resample_reference(volume,source_affine,target_shape,target_affine,*,allow_unfiltered_reduction=False,allow_boundary_fill=False,fill_value=0.):
    data=np.asarray(volume)
    if data.ndim!=3 or not np.isfinite(data).all():raise ValueError('Finite 3D array required')
    if np.iscomplexobj(data) or not np.isfinite(fill_value):raise ValueError('Real data and finite fill required')
    dst=checked_shape(target_shape)
    matrix,offset,meta=grid_contract(data.shape,source_affine,dst,target_affine)
    if not meta['all_target_voxel_centers_inside_source'] and not allow_boundary_fill:raise ValueError('Target grid outside source extent; explicit fill policy required')
    if meta['potential_input_lattice_reduction'] and not allow_unfiltered_reduction:raise ValueError('Potential reduction needs an explicit anti-aliasing policy; reference has none')
    # Nearest extension only absorbs tiny floating boundary errors on in-domain grids.
    mode='constant' if allow_boundary_fill else 'nearest'
    result=affine_transform(data.astype(np.float64,copy=False),matrix,offset=offset,output_shape=dst,order=1,mode=mode,cval=float(fill_value),prefilter=False)
    return result,meta
