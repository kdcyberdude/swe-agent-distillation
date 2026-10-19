"""Finish geometry on retained successful vendor reports; never recapture GPU work."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import small_sft_unscoped_kernel_cost as geometry

R=Path(__file__).resolve().parents[2]
O=R/'benchmarks/results/training_perf/small_sft70_20261016'
Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):return json.loads(p.read_text())

if __name__=='__main__':
    manifest=read(O/'compressed_MLP_scratch_nsys_finish_inputs_v1.json')
    for name,expected in manifest['files'].items():assert sha(Path(name))==expected,name
    previous=read(Q/'small-sft70-compressed-MLP-scratch-nsys-readout-CPU-20261018-v1/receipt.json')
    assert previous['exit_code']==1 and not previous['timed_out']
    output=O/'compressed-MLP-scratch-nsys-stats-v1'
    summary=O/'compressed_MLP_scratch_nsys_summary_v1.json'
    target=O/'compressed_MLP_scratch_kernel_geometry_v1.json'
    for p in (O/'compressed_MLP_scratch_nsys_integrity_closed_v1.json',summary,output/'result.json'):assert read(p)['passed']
    reports=read(output/'result.json')['reports']
    for name,meta in reports.items():assert sha(Path(name))==meta['sha256']
    source=inspect.getsource(geometry.main)
    before='Rejected forward-only service candidate, not current-best timing.'
    assert source.count(before)==1
    source=source.replace(before,'Compressed MLP scratch candidate diagnostic timing.',1)
    scope=dict(vars(geometry));exec(compile(source,__file__+':geometry','exec'),scope)
    sys.argv=[sys.argv[0],'--summary',str(summary),'--trace',str(output/'report_cuda_gpu_trace_nvtx-name.csv'),'--output',str(target)]
    scope['main']()
    assert read(target)['passed']
    (output/'analysis.json').open('x').write(json.dumps(dict(passed=True,summary=str(summary),geometry=str(target),partial_readout_failure_preserved=True,scope='Original rawcapture/integrity/vendorreports/summary reused by exactSHA. Final geometryguard fixed only; all activity totals/counts/unions must match. Diagnostic only, no cross-device causal gain/MFU claim.'),indent=2)+'\n')
