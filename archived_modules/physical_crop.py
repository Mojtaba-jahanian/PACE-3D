"""Bounded, linear physical-space crops. No lattice reduction, no data mutation."""
import itertools
import numpy as np
from scipy.ndimage import affine_transform

def physical_crop(volume,source_affine,center_lps,extent_mm=(32.,32.,32.),max_output_voxels=4_000_000,max_input_voxels=8_000_000,samples_per_axis=None):
 A=np.asarray(source_affine,float);c=np.asarray(center_lps,float);extent=np.asarray(extent_mm,float)
 if A.shape!=(4,4) or not np.isfinite(A).all() or not np.allclose(A[3],[0,0,0,1]) or np.linalg.cond(A[:3,:3])>1e8:raise ValueError('Invalid source affine')
 if volume.ndim!=3 or c.shape!=(3,) or extent.shape!=(3,) or not np.isfinite(np.r_[c,extent]).all() or np.any(extent<=0):raise ValueError('Invalid crop contract')
 h=np.linalg.norm(A[:3,:3],axis=0);directions=A[:3,:3]/h
 # ceil ensures target sampling is no coarser than the source along each native axis.
 n=np.ceil(extent/h).astype(int)
 if samples_per_axis is not None:
  values=np.asarray(samples_per_axis)
  if values.shape!=(3,) or not np.isfinite(values).all() or np.any(values<1) or np.any(values!=np.floor(values)):raise ValueError('Invalid target shape xyz')
  n=values.astype(int)
 step=extent/n;shape=tuple(int(x) for x in n[::-1])
 if np.prod(n,dtype=np.int64)>max_output_voxels:raise ValueError('Crop exceeds output memory budget')
 T=np.eye(4);T[:3,:3]=directions*step;T[:3,3]=c-directions@((extent-step)/2)
 pull=np.linalg.solve(A,T)
 if not np.allclose(pull[:3,:3],np.diag(step/h),atol=1e-9,rtol=0) or np.max(np.linalg.svd(pull[:3,:3],compute_uv=False))>1+1e-9:raise ValueError('Reduction/rotation unsupported by this crop loader')
 corners=np.array(list(itertools.product(*[(0,int(x)-1) for x in n])),float);mapped=corners@pull[:3,:3].T+pull[:3,3];dims=np.asarray(volume.shape[::-1])
 if np.any(mapped<0) or np.any(mapped>dims-1):raise ValueError('Crop centers outside source; no silent boundary fill')
 lower=np.maximum(0,np.floor(mapped.min(0)).astype(int)-1);upper=np.minimum(dims,np.ceil(mapped.max(0)).astype(int)+2)
 if np.prod(upper-lower,dtype=np.int64)>max_input_voxels:raise ValueError('Crop exceeds input-block memory budget')
 slices=tuple(slice(int(lo),int(hi)) for lo,hi in zip(lower[::-1],upper[::-1]));block=np.asarray(volume[slices],dtype=np.float64)
 if not np.isfinite(block).all():raise ValueError('Nonfinite source block')
 P=np.eye(3)[::-1];matrix=P@pull[:3,:3]@P;offset=P@(pull[:3,3]-lower)
 # All target centers are in bounds; nearest mode only protects roundoff at endpoints.
 out=affine_transform(block,matrix,offset=offset,output_shape=shape,order=1,mode='nearest',prefilter=False).astype(np.float32)
 if not np.isfinite(out).all():raise ValueError('Nonfinite output crop')
 return out,T,{'shape_zyx':list(shape),'requested_axis_cell_extents_mm':extent.tolist(),'actual_axis_cell_extents_mm':(n*step).tolist(),'target_axis_spacing_mm':step.tolist(),'target_center_lps_mm':(T@np.r_[(n-1)/2,1])[:3].tolist(),'source_block_shape_zyx':list(block.shape),'source_block_bytes_float64':int(block.nbytes),'crop_bytes_float32':int(out.nbytes),'interpolation':'linear; no reduction; no boundary fill','anti_aliasing_applied':False,'center_span_mm':((n-1)*step).tolist(),'source_frame':'LPS','cell_support_interpretation':'native-axis parallelepiped; axes need not be orthogonal if source has shear'}
