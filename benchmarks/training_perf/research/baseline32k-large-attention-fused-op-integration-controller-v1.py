"""Original queued controller; one historical whole-attention numerical case."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
worker=load('integration-worker-v1');old=load('numerical-controller-v1')
WORKER=worker.ENTRY
root_identity=FunctionType(old.root_identity.__code__,dict(old.root_identity.__globals__,worker=worker),'root_identity')
edits=[("OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdout=log,stderr=subprocess.STDOUT,",
    "OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TRITON_CACHE_DIR=str(output/'triton-cache')),stdout=log,stderr=subprocess.STDOUT,"),
    ("=={'full256','tail'}","=={'global1924'}"),
    ('Both actual fixture executions completed under current admission','Actual complete historical global fixture execution under current admission'),
    ('GPU2 matched actual full/tail global dK/dV contraction only','GPU2 historical1924 whole-global FW/VJP numerical integration only')]
main=worker.operation.numeric.private(old.main,edits,dict(worker=worker,WORKER=WORKER,
    root_identity=root_identity,__file__=__file__,__doc__=__doc__))
if __name__=='__main__':main()
