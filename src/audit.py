"""Recalculate D08 summary-level audit; no raw-image or model inference."""
import argparse, csv, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
METHODS=['B02','B03','B04','B05','B06','B07','B08','M01']
SOURCE_SHA="e4c676631e27737f0b30b1255523d06fe6d854825bcf5ff501b3071d4b2ac7ed"
def read(name):
    with (ROOT/'data'/name).open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
def compute():
    rows=read('endpoint_contrasts.csv')
    a=np.array([[float(r[k]) for k in ('unpaired_top1_minus_center_mm','unpaired_best32_minus_grid_mm','paired_top1_minus_center_mm','paired_best32_minus_grid_mm')] for r in rows])
    assert a.shape==(10,4)
    b=np.column_stack([a[:,2],a[:,0],a[:,2]-a[:,0],a[:,3],a[:,1],a[:,3]-a[:,1]])
    rng=np.random.default_rng(20261211)
    idx=rng.integers(0,10,(100000,10)); q=np.quantile(b[idx].mean(1),[.025,.975],axis=0).T
    pilot=read('pilot_proposals.csv'); assert [r['method'] for r in pilot]==METHODS
    k02=np.array([float(r['hits_at_4mm_of_4'])*25 for r in pilot])
    miss=np.array([[float(r[m]) for m in METHODS] for r in read('proposal_miss_percent.csv')]); assert miss.shape==(9,8)
    c=100-miss; c9=c.mean(0); c10=(c.sum(0)+k02)/10; d=c[:,6]-c[:,2]; loo=(d.sum()-d)/8
    return {'source_sha256':SOURCE_SHA,'scope':'Publication-level consistency only; no raw prediction or DICOM audit','bootstrap_contrasts':['paired-center top1','unpaired-center top1','paired-unpaired top1','paired-grid best32','unpaired-grid best32','paired-unpaired best32'],'bootstrap_means_rounded_input':b.mean(0).tolist(),'bootstrap_percentile_ranges_rounded_input':q.tolist(),'proposal_methods':METHODS,'nine_scan_coverage_percent':c9.tolist(),'ten_scan_coverage_percent':c10.tolist(),'B08_minus_B04_nine_pp':float(d.mean()),'B08_minus_B04_ten_pp':float(c10[6]-c10[2]),'B08_minus_B04_LOO_range_pp':[float(loo.min()),float(loo.max())],'B04_minus_B02_per_scan_pp':(c[:,2]-c[:,0]).tolist(),'gate_10pp_met':bool(d.mean()>=10)}
def verify(out):
    expected=json.loads((ROOT/'results'/'expected_audit.json').read_text())
    assert out.keys()==expected.keys()
    for key,value in expected.items():
        if isinstance(value,(float,int)) and not isinstance(value,bool): np.testing.assert_allclose(out[key],value,rtol=0,atol=1e-10)
        elif isinstance(value,list) and value and not isinstance(value[0],str): np.testing.assert_allclose(out[key],value,rtol=0,atol=1e-10)
        else: assert out[key]==value,key
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--check',action='store_true'); p.add_argument('--output',type=Path); args=p.parse_args()
    out=compute()
    if args.check: verify(out)
    content=json.dumps(out,indent=2)+'\n'
    if args.output: args.output.write_text(content,encoding='utf-8')
    else: print(content,end='')
    if args.check: print('SUMMARY_AUDIT_PASS')
