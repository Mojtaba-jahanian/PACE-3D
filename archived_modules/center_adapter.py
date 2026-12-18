"""First-head positive-anchor smoke adapter; NOT complete detection training/evaluation."""
import numpy as np

def target_geometry(shape_zyx,grid_zyx,A,roi):
 A=np.asarray(A,float);shape=np.asarray(shape_zyx,int);grid=np.asarray(grid_zyx,int)
 if A.shape!=(4,4) or not np.isfinite(A).all() or np.any(shape<1) or np.any(grid<1):raise ValueError('Invalid target geometry')
 center=np.linalg.solve(A,np.r_[roi['center_lps_mm'],1])[:3]
 if not np.isfinite(center).all() or np.any(center<0) or np.any(center>shape[::-1]-.5):raise ValueError('Target outside declared center domain; no clipping')
 stride=shape[::-1]/grid[::-1];cell=np.floor(center/stride).astype(int)
 if np.any(cell<0) or np.any(cell>=grid[::-1]):raise ValueError('Target center outside feature grid')
 uv=np.linalg.solve(A,np.c_[roi['corners_lps_mm'],np.ones(8)].T).T[:,:3]
 if np.any(uv<-.5-1e-6) or np.any(uv>shape[::-1]-.5+1e-6):raise ValueError('Anchor ROI clipped')
 size=np.ptp(uv,axis=0)
 if not np.isfinite(size).all() or np.any(size<=0):raise ValueError('Invalid target size')
 return {'cell_xyz':cell,'stride_xyz':stride,'offset_xyz':center/stride-cell,'log_aabb_size_over_stride':np.log(size/stride),'target_voxel_xyz':center}

def positive_anchor(outputs,shape_zyx,A,roi):
 import torch
 import torch.nn.functional as F
 obj,reg,_=outputs[0];g=target_geometry(shape_zyx,obj.shape[-3:],A,roi);x,y,z=map(int,g['cell_xyz']);raw=reg[0,:,z,y,x];logit=obj[0,0,z,y,x]
 target=torch.as_tensor(np.r_[g['offset_xyz'],g['log_aabb_size_over_stride']],dtype=raw.dtype,device=raw.device)
 decoded=torch.cat([torch.sigmoid(raw[:3]),raw[3:]])
 sup=F.smooth_l1_loss(decoded,target)+F.binary_cross_entropy_with_logits(logit,torch.ones_like(logit))
 cell=torch.as_tensor(g['cell_xyz'],dtype=torch.float64,device=raw.device);stride=torch.as_tensor(g['stride_xyz'],dtype=torch.float64,device=raw.device)
 center_voxel=(cell+torch.sigmoid(raw[:3]).to(torch.float64))*stride
 M=torch.as_tensor(A,dtype=torch.float64,device=raw.device);world=M[:3,:3]@center_voxel+M[:3,3]
 return {'world':world,'raw':raw,'sup':sup,'cell_xyz':g['cell_xyz'].tolist(),'stride_xyz':g['stride_xyz'].tolist()}

def pair_loss(a,b,tau_mm=0.):
 import torch
 return torch.clamp(torch.linalg.vector_norm(a-b.detach())-tau_mm,min=0).square()
