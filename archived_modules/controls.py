"""Geometry-only proposals. No label, object identity, image, or model input."""
import itertools,numpy as np
K=(1,5,10,32);RADII=(1,2,4)
def proposals(shape_xyz,affine):
 n=np.asarray(shape_xyz,dtype=int);A=np.asarray(affine,dtype=float)
 if n.shape!=(3,) or np.any(n<5) or A.shape!=(4,4) or not np.isfinite(A).all() or abs(np.linalg.det(A[:3,:3]))<1e-12:raise ValueError('Invalid geometry')
 if not np.allclose(A[3],[0,0,0,1],atol=1e-12):raise ValueError('Invalid affine last row')
 # Fixed5^3 interior lattice, in cell-support fractions. Center index62.
 f=np.array(list(itertools.product([.1,.3,.5,.7,.9],repeat=3)))
 u=f*n-.5;world=u@A[:3,:3].T+A[:3,3]
 chosen=[62];remaining=np.ones(125,dtype=bool);remaining[62]=False
 while len(chosen)<32:
  dist=((world[:,None]-world[chosen][None])**2).sum(-1).min(1)
  # Round only selection distances for reproducible ties; coordinates unchanged.
  score=np.round(dist,10);score[~remaining]=-1
  i=int(np.argmax(score));chosen.append(i);remaining[i]=False
 return {'crop_center_lps_mm':world[62].tolist(),'grid_centers_lps_mm':world[chosen].tolist(),'lattice_indices':chosen,'lattice_cell_fractions':f[chosen].tolist()}
def metrics(centers,reference):
 c=np.asarray(centers,float);q=np.asarray(reference,float)
 if c.ndim!=2 or c.shape[1]!=3 or q.shape!=(3,) or not np.isfinite(c).all() or not np.isfinite(q).all():raise ValueError('Nonfinite coordinate')
 d=np.linalg.norm(c-q,axis=1)
 return {'top1_error_mm':float(d[0]),'nearest_error_mm_by_k':{str(k):float(d[:k].min()) for k in K},'retrieval_by_k_radius':{str(k):{str(t):bool(d[:k].min()<=t) for t in RADII} for k in K}}
def canonical_sha(x):
 import hashlib,json
 return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
