"""Candidate selection has no label argument. First head, no NMS, fixed rank budgets."""
import numpy as np

def candidates(logits,reg,shape_zyx,affine,kmax=32):
 logits=np.asarray(logits,dtype=float);reg=np.asarray(reg,dtype=float);A=np.asarray(affine,dtype=float);n=np.asarray(shape_zyx,dtype=int)
 if logits.ndim!=3 or reg.shape!=(6,*logits.shape) or n.shape!=(3,) or np.any(n<1) or A.shape!=(4,4) or kmax<1:raise ValueError('Invalid shapes')
 if not all(np.isfinite(x).all() for x in [logits,reg,A]):raise ValueError('Nonfinite output')
 stride=n[::-1]/np.asarray(logits.shape[::-1]);flat=np.arange(logits.size);z,y,x=np.unravel_index(flat,logits.shape)
 raw=reg[:3].reshape(3,-1).T;sig=np.exp(-np.logaddexp(0,-raw));u=(np.c_[x,y,z]+sig)*stride
 valid=np.all((u>=0)&(u<=n[::-1]-.5),axis=1);idx=flat[valid]
 order=np.lexsort((idx,-logits.ravel()[idx]));idx=idx[order[:kmax]]
 if len(idx)<kmax:raise ValueError('Insufficient in-support candidates; no padding')
 return {'flat_indices':idx.tolist(),'logits':logits.ravel()[idx].tolist(),'centers_lps_mm':(u[idx]@A[:3,:3].T+A[:3,3]).tolist(),'eligible_cells':int(valid.sum()),'total_cells':int(logits.size)}

def evaluate(selected,reference):
 q=np.asarray(reference,float);c=np.asarray(selected['centers_lps_mm'],float)
 if q.shape!=(3,) or not np.isfinite(q).all():raise ValueError('Invalid reference')
 d=np.linalg.norm(c-q,axis=1);return {'top1_error_mm':float(d[0]),'nearest_error_mm_by_k':{str(k):float(d[:k].min()) for k in [1,5,10,32]},'retrieval_by_k_radius':{str(k):{str(t):bool(d[:k].min()<=t) for t in [1,2,4]} for k in [1,5,10,32]}}
