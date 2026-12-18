"""Verify archived scalar exports; no coordinates, images, checkpoints or training."""
from pathlib import Path
from collections import defaultdict
import json,csv,math,statistics as st
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'evidence_metrics'
def read(p):return json.loads((ROOT/p).read_text())
def same(a,b):
    if not math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-10):raise AssertionError((a,b))
def macro(rows,fn):
    groups=defaultdict(list)
    for r in rows:groups[r['case_key']].append(fn(r))
    return st.mean(st.mean(v) for v in groups.values())
def verify():
    t=[[json.loads(x) for x in (ROOT/f'stage50/arm{i}_trace.jsonl').read_text().splitlines()] for i in [0,1]]
    for a in t:assert len(a)==184 and [r['update'] for r in a]==list(range(1,185))
    for a,b in zip(*t):assert all(a[k]==b[k] for k in ['update','pass','case_key','object_id'])
    for ep,s in enumerate(read('stage50/pass_summaries.json')):
        for field,short in [('supervised_sum_before_update','supervised'),('pair_mm2_before_update','pair_mm2'),('common_diagnostic_before_update','common')]:
            v=[np.array([r[field] for r in a if r['pass']==ep]) for a in t];assert all(len(x)==46 for x in v)
            same(v[0].mean(),s[short+'_arm0_mean']);same(v[1].mean(),s[short+'_arm1_mean']);same((v[1]-v[0]).mean(),s[short+'_arm1_minus_arm0'])
    rows=read('stage52/object_metrics.json');assert len(rows)==150
    for s in read('stage52/expected_summaries.json'):
        sub=[r for r in rows if all(r[k]==s[k] for k in ('cohort','arm'))];assert len(sub)==s['objects'] and len({r['case_key'] for r in sub})==s['cases']
        for view in range(2):
            for k in ['center_error_mm','size_axis_mae_mm','world_aabb_envelope_iou','assigned_cell_midpoint_center_error_mm','assigned_cell_max_center_error_bound_mm']:
                same(macro(sub,lambda r:r['views'][view][k]),s[f'{k}_view{view}'])
        same(macro(sub,lambda r:r['cross_view_center_distance_mm']),s['cross_view_center_distance_mm'])
    rows=read('stage54/object_metrics.json');assert len(rows)==450
    for s in read('stage54/expected_summaries.json'):
        sub=[r for r in rows if all(r[k]==s[k] for k in ('cohort','arm','view'))];assert len(sub)==s['objects'] and len({r['case_key'] for r in sub})==s['cases']
        same(macro(sub,lambda r:r['metrics']['top1_error_mm']),s['top1_error_mm'])
        for k in ('1','5','10','32'):
            same(macro(sub,lambda r:r['metrics']['nearest_error_mm_by_k'][k]),s['nearest_error_mm_by_k'][k])
            for rad in ('1','2','4'):same(macro(sub,lambda r:r['metrics']['retrieval_by_k_radius'][k][rad]),s['retrieval_by_k_radius'][k][rad])
    print('PASS: Stage 50 paired traces; Stage 52 scalar aggregates; Stage 54 scalar aggregates')
if __name__=='__main__':verify()
