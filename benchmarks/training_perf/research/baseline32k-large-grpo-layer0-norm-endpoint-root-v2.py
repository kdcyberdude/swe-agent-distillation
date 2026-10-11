"""Same held norm admission with imported-helper closure in actual runtime review."""
import argparse
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

base=__import__('baseline32k-large-grpo-layer0-norm-endpoint-root-v1')
worker=base.worker
EXTRA=[Path(__file__).resolve(),Path(base.__file__).resolve(),
    worker.HERE/'baseline32k-large-attention-fused-op-contraction-v1.py',
    worker.HERE/'pm_sft_pcie_nvml_v1.py',worker.ROOT/'benchmarks/gpu_setup/run.py',
    worker.operation.SITE/'pynvml.py',worker.operation.SITE/'vllm/ir/op.py',
    worker.operation.SITE/'vllm/envs.py',worker.operation.SITE/'vllm/platforms/__init__.py',
    worker.operation.SITE/'vllm/platforms/cuda.py']
REVIEW=worker.HERE/(worker.PREFIX+'root-review-v2.json')
MANIFEST=worker.HERE/(worker.PREFIX+'manifest-v2.json')
def write(path,value):
    if path==REVIEW:
        extra={str(source):worker.sha(source) for source in EXTRA}
        worker.require(all(name not in value['reviewed_source_sha256'] or value['reviewed_source_sha256'][name]==digest
            for name,digest in extra.items()),'No conflicting imported helper source identity')
        value['additional_source_sha256'].update(extra);value['reviewed_source_sha256'].update(extra)
        value['held_PREP_bytes_unchanged']=True
        value['source_scope']='Known local executable/imported-helper closure plus selected installed norm/operator endpoints; not a whole framework package scan.'
    return worker.write(path,value)
scope=dict(base.admit.__globals__,worker=SimpleNamespace(**dict(vars(worker),write=write)),
    REVIEW=REVIEW,MANIFEST=MANIFEST,__file__=__file__)
admit=FunctionType(base.admit.__code__,scope,'admit')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},'Root CPU46 fresh admission only')
        print(worker.native.json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0}')
