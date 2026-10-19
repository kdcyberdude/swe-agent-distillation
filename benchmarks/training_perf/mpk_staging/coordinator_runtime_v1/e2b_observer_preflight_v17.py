"""Exact-image import and worker ABI check; no model or CUDA execution."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--spec', type=Path, required=True)
parser.add_argument('--spec-sha256', required=True)
args = parser.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    raise ValueError('CPU-only probe requires an empty device mask')
from gates import read_spec
from runtime_factory_v1.factory import validate_spec
spec, data, reference = read_spec(args.spec, args.spec_sha256)
factory_env = {'ADK_MPK_ADMITTED': spec['queue_label'], 'CUDA_VISIBLE_DEVICES': spec['GPU_uuid']}
for key in ('factory_spec_path', 'numerical_factory_spec_path'):
    validate_spec(spec[key], spec['source_sha256'][spec[key]], environ=factory_env)

import torch
if torch.cuda._initialized:
    raise RuntimeError('CPU import initialized CUDA')
def denied(name):
    def reject(*args, **kwargs):
        raise RuntimeError('CPU probe attempted CUDA: ' + name)
    return reject
for name in ('_lazy_init', 'init', 'current_device', 'get_device_capability', 'get_device_properties', 'set_device'):
    setattr(torch.cuda, name, denied(name))
torch._C._cuda_init = denied('_cuda_init')
query_counts = {}
def unavailable(name, value):
    def stub(*args, **kwargs):
        query_counts[name] = query_counts.get(name, 0) + 1
        return value
    return stub
torch.cuda.is_available = unavailable('is_available', False)
torch.cuda.device_count = unavailable('device_count', 0)

import native_worker
import capture
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.worker_base import WorkerWrapperBase
from vllm.config import VllmConfig
assert issubclass(native_worker.E2BObservedWorker, Worker)
native_signature = inspect.signature(Worker.load_model)
native_signature.bind(object(), load_dummy_weights=False)
assert 'load_model' in native_worker.E2BObservedWorker.__dict__
wrapper_source = inspect.getsource(WorkerWrapperBase.init_worker)
assert 'worker_extension_cls' in wrapper_source and '__bases__' in wrapper_source
assert not set(capture.E2BNumericalCapture.__dict__).intersection({'load_model', '__init__'})
assert callable(Worker.get_model)
assert not torch.cuda._initialized
print(json.dumps({
    'passed': True, 'spec_sha256': args.spec_sha256,
    'source_pins': len(spec['source_sha256']), 'actual_inputs': len(data['requests']),
    'reference_tokens': len(reference['token_ids']),
    'Worker_load_model_signature': str(native_signature),
    'worker_source_sha256': hashlib.sha256(Path(inspect.getfile(Worker)).read_bytes()).hexdigest(),
    'worker_wrapper_source_sha256': hashlib.sha256(Path(inspect.getfile(WorkerWrapperBase)).read_bytes()).hexdigest(),
    'extension_methods': sorted(n for n in capture.E2BNumericalCapture.__dict__ if not n.startswith('__')),
    'CUDA_calls': 0, 'inert_CPU_query_stub_calls': query_counts, 'model_startups': 0,
    'scope': 'CPU import/ABI only; compiler capture and runtime observer require GPU screen'
}))
