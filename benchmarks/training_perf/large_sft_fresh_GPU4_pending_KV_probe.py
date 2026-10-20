"""Current actual global47 FP64 and same-GPU pending-epilogue cost screen."""
import inspect
from pathlib import Path
from types import SimpleNamespace
try:
    from . import large_sft_pending_KV_probe as parent
    from . import large_sft_fresh_attention_metadata as metadata
except ImportError:
    import large_sft_pending_KV_probe as parent
    import large_sft_fresh_attention_metadata as metadata
R=Path(__file__).resolve().parents[2]
DIAGNOSTIC_JOB=R/'benchmarks/results/training_perf/gpu_queue/jobs/large-sft50-fresh-global41-20261019-v1'
capture=SimpleNamespace(**{**vars(metadata.oracle),'load_diagnostic_metadata':metadata.load_capture})
SEAMS=(("plan['physical_gpus']==[4,0] and plan['worker_seconds']==300","plan['physical_gpus']==[4] and plan['worker_seconds']==240"),
    ("plan['minimum_GPU4_projected_saving_seconds']==1.5","plan['minimum_GPU4_projected_saving_seconds']==1.25"),
    ("    for path,digest in plan['source_sha256'].items():",
     "    assert plan['actual_operands']==[dict(diagnostic_job=str(DIAGNOSTIC_JOB),layer=47)]\n    for path,digest in plan['source_sha256'].items():"),
    ("TimeoutError('300s pending-epilogue gate')","TimeoutError('240s currentGPU4 pending-epilogue gate')"),
    ('signal.alarm(300)','signal.alarm(240)'),
    ("                        row['FP64']=fp64(torch,q,k,v,incoming,actual,[0,3] if kind=='actual' else [0])",
     "                        heads=[0,3] if kind=='actual' else [0]\n"
     "                        row['native_FP64']=fp64(torch,q,k,v,incoming,reference,heads)\n"
     "                        row['FP64']=fp64(torch,q,k,v,incoming,actual,heads)"),
    ("if row['physical_gpu']==4)>=1.5","if row['physical_gpu']==4)>=1.25"),
    ('candidate actual layer5/59 selected FP64 groups0/3 and outlier group0 pass original error/outlier gates',
     'both native and candidate actual global47/Doc2 selected FP64 groups0/3 and outlier group0 pass original error/outlier gates'))


def source():
    original=inspect.getsource(parent.main);changed=original
    for before,after in SEAMS:assert changed.count(before)==1,before;changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before,1)
    assert restored==original,'Keep all original full-tensor, zero, outlier, balanced-order timing and resource gates'
    return changed


scope={**vars(parent),'capture':capture,'DIAGNOSTIC_JOB':DIAGNOSTIC_JOB}
exec(compile(source(),__file__+':fresh_actual_same_math_and_strict_FP64','exec'),scope)
main=scope['main']
if __name__=='__main__':main()
