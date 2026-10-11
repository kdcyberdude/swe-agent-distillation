"""Same seven-FD numerical controller with truthful per-case completion roles."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
def load(suffix,name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
worker=load('numerical-worker-v2.py','masked_case_worker2')
old=load('numerical-controller-v1.py','frozen_case_controller1')
WORKER=worker.ENTRY
root_identity=FunctionType(old.root_identity.__code__,dict(old.root_identity.__globals__,worker=worker),'root_identity')


def completed_case(row,plan):
    return row['case_role']==plan['case_roles'][row['label']] and (
        row['incoming_norm_FP32']==0 if row['label']=='full256' else row['incoming_norm_FP32']>0)


edits=[("OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdout=log,stderr=subprocess.STDOUT,",
        "OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TRITON_CACHE_DIR=str(output/'triton-cache')),stdout=log,stderr=subprocess.STDOUT,"),
    ("and worker.sha(row['path'])==row['sha256'] and row['incoming_norm_FP32']>0,",
        "and worker.sha(row['path'])==row['sha256'] and completed_case(row,plan),")]
main=worker.private(old.main,edits,dict(worker=worker,WORKER=WORKER,root_identity=root_identity,
    completed_case=completed_case,__file__=__file__,__doc__=__doc__))
if __name__=='__main__':main()
