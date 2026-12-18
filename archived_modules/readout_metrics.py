"""Conditional positive-anchor metrics; neither detection nor FROC."""
from collections import defaultdict
import itertools
import numpy as np

def object_metrics(pred_center_lps,pred_width_vox,affine,roi_corners_lps,reference_center_lps):
 c=np.asarray(pred_center_lps,float);w=np.asarray(pred_width_vox,float);A=np.asarray(affine,float);corners=np.asarray(roi_corners_lps,float);ref=np.asarray(reference_center_lps,float)
 if c.shape!=(3,) or w.shape!=(3,) or A.shape!=(4,4) or corners.shape!=(8,3) or ref.shape!=(3,) or not np.isfinite(np.r_[c,w,A.ravel(),corners.ravel(),ref]).all() or np.any(w<=0) or np.linalg.cond(A[:3,:3])>1e8:raise ValueError('Invalid metric input')
 uv=np.linalg.solve(A,np.c_[corners,np.ones(8)].T).T[:,:3];targetw=np.ptp(uv,axis=0);spacing=np.linalg.norm(A[:3,:3],axis=0)
 pc=c+np.array(list(itertools.product([-.5,.5],repeat=3)))*w@A[:3,:3].T
 p0,p1=pc.min(0),pc.max(0);g0,g1=corners.min(0),corners.max(0);inter=np.prod(np.maximum(0,np.minimum(p1,g1)-np.maximum(p0,g0)));union=np.prod(p1-p0)+np.prod(g1-g0)-inter
 if union<=0:raise ValueError('Degenerate physical envelope')
 return {'center_error_mm':float(np.linalg.norm(c-ref)),'size_axis_mae_mm':float(np.mean(abs(w-targetw)*spacing)),'world_aabb_envelope_iou':float(inter/union),'predicted_center_lps_mm':c.tolist(),'predicted_axis_size_mm':(w*spacing).tolist(),'reference_axis_envelope_size_mm':(targetw*spacing).tolist()}

def aggregate(rows):
 """Mean over objects within case, then equal weight to each case."""
 groups=defaultdict(list)
 for r in rows:groups[(r['cohort'],r['arm'],r['case_key'])].append(r)
 case_rows=[]
 for (cohort,arm,key),rr in sorted(groups.items()):
  out={'cohort':cohort,'arm':arm,'case_key':key,'objects':len(rr)}
  for metric in ['center_error_mm','size_axis_mae_mm','world_aabb_envelope_iou','assigned_cell_midpoint_center_error_mm','assigned_cell_max_center_error_bound_mm']:
   for v in [0,1]:out[f'{metric}_view{v}']=float(np.mean([r['views'][v][metric] for r in rr]))
  out['center_error_mean_views_mm']=float(np.mean([out['center_error_mm_view0'],out['center_error_mm_view1']]))
  out['center_error_worst_view_mm']=float(np.mean([max(r['views'][v]['center_error_mm'] for v in [0,1]) for r in rr]))
  out['cross_view_center_distance_mm']=float(np.mean([r['cross_view_center_distance_mm'] for r in rr]));case_rows.append(out)
 summaries=[]
 for cohort,arm in sorted({(r['cohort'],r['arm']) for r in case_rows}):
  rr=[r for r in case_rows if r['cohort']==cohort and r['arm']==arm];out={'cohort':cohort,'arm':arm,'cases':len(rr),'objects':sum(r['objects'] for r in rr)}
  for key in rr[0]:
   if key not in ['cohort','arm','case_key','objects']:out[key]=float(np.mean([r[key] for r in rr]))
  summaries.append(out)
 diffs=[]
 for cohort,key in sorted({(r['cohort'],r['case_key']) for r in case_rows}):
  arms={r['arm']:r for r in case_rows if r['cohort']==cohort and r['case_key']==key}
  if set(arms)!={0,1}:raise ValueError('Unmatched arm/case')
  d={'cohort':cohort,'case_key':key,'definition':'arm1 minus arm0'}
  for k,v in arms[0].items():
   if k not in ['cohort','arm','case_key','objects']:d[k]=arms[1][k]-v
  diffs.append(d)
 return {'case_metrics':case_rows,'case_balanced_summaries':summaries,'paired_case_differences':diffs,'inferential_statistics':'none; development cohorts, patient independence unverified'}

def oracle_cell_baseline(cell_xyz,stride_xyz,affine,reference_center_lps):
 cell=np.asarray(cell_xyz,float);s=np.asarray(stride_xyz,float);A=np.asarray(affine,float);ref=np.asarray(reference_center_lps,float)
 corners=(cell+np.array(list(itertools.product([0.,1.],repeat=3))))*s
 world=corners@A[:3,:3].T+A[:3,3];mid=A[:3,:3]@((cell+.5)*s)+A[:3,3]
 return {'assigned_cell_midpoint_center_error_mm':float(np.linalg.norm(mid-ref)),'assigned_cell_max_center_error_bound_mm':float(np.linalg.norm(world-ref,axis=1).max())}
