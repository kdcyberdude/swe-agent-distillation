import gzip
import json
from pathlib import Path
import runpy

def test_trace_union_separates_NCCL_wait_and_overlapping_compute(tmp_path):
    audit = runpy.run_path(str(Path(__file__).resolve().parents[1] /
        'inference_records/performance/31b_mfu50_20261018/preparation/audit_profile.py'))
    trace = dict(distributedInfo=dict(rank=2),deviceProperties=[dict(id=2,name='CPU fixture')],
        traceEvents=[dict(ph='X',cat='kernel',name=name,ts=start,dur=duration,pid=2,args=dict(device=2))
            for name,start,duration in [('ncclDevKernel_SendRecv',0,4),('marlin::Marlin',1,2)]])
    path = tmp_path/'trace.json.gz'
    with gzip.open(path,'wt') as stream:
        json.dump(trace,stream)
    result = audit['trace_report'](path)
    assert result['rank']==2 and result['GPU_activity_union_seconds']==4e-6
    assert result['non_NCCL_activity_union_seconds']==2e-6
    assert result['NCCL_only_activity_seconds']==2e-6
    assert result['category_union_seconds']==dict(NCCL=4e-6,QAT_Marlin=2e-6)
    trace['traceEvents']=[]
    with gzip.open(path,'wt') as stream:
        json.dump(trace,stream)
    empty = audit['trace_report'](path)
    assert empty['CUDA_events']==0 and 'GPU_activity_union_seconds' not in empty
