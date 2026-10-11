"""CPU-only numerical source proof and inactive root probe proposals."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
os.sched_setaffinity(0, {43})
HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-small-default-20261011-'
began = time.monotonic()
worker_path = HERE / (PREFIX + 'numerical-worker-v1.py')
spec = importlib.util.spec_from_file_location('_small_numerical_cpu_source', worker_path)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
binding_path = HERE / (PREFIX + 'tiled-binding-v1.py')
spec = importlib.util.spec_from_file_location('_small_binding_cpu_source', binding_path)
binding = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = binding
spec.loader.exec_module(binding)
candidate = binding.load_candidate()
generic = candidate.provider()
paths = [worker_path, binding_path, HERE / 'e2b-sft-32k-context-resume-20261011-attention-candidate-v1.py',
    candidate.PROVIDER, HERE / 'e2b_attention_candidate_v2_integration.py',
    HERE / (PREFIX + 'source-proof-v1.py'), HERE / (PREFIX + 'source-proof-v1.json'),
    *[HERE / name for name, _ in generic.SOURCES.values()]]
pins = {}
source_bytes = 0
for path in paths:
    raw = path.read_bytes()
    source_bytes += len(raw)
    pins[str(path)] = hashlib.sha256(raw).hexdigest()
    if path.suffix == '.py':
        ast.parse(raw)
assert source_bytes < 32 * 2**20
proof = json.loads((HERE / (PREFIX + 'source-proof-v1.json')).read_text())
assert proof['passed'] and proof['GPU_calls'] == proof['framework_imports'] == 0
assert proof['source_sha256'][str(binding_path)] == pins[str(binding_path)]
assert worker.QUERY_ROWS == tuple(sorted(set(worker.QUERY_ROWS))) and len(worker.QUERY_ROWS) == 16
assert set((0, 1, 511, 512, 513, 16383, 16384, 32766, 32767)) <= set(worker.QUERY_ROWS)
raw = worker_path.read_text()
tree = ast.parse(raw)
assert not any(isinstance(node, ast.Attribute) and node.attr in ('double', 'float64') for node in ast.walk(tree))
assert "qq = q.index_select(2, indices).detach().requires_grad_()" in raw
assert "gradients = torch.autograd.grad(output, (qr, kr, vr), incoming.float())" in raw
assert "gk.add_(ds[:, head:head+1].transpose(-1, -2) @ qq[:, head:head+1])" in raw
assert 'core.forward(q, k, v, window)' in raw and 'core.vjp(q, k, v, incoming, window)' in raw
assert 'incoming.index_copy_(1, indices, sparse)' in raw
assert 'reference_resolution_pass' in raw and 'spread never enlarges the acceptance tolerance' in raw
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
proposals = []
for scope in ('local', 'global'):
    proposal = {'schema': 'small_GRPO32K_sparse_reference_probe_v1', 'dispatch_allowed': False,
        'root_authorized_once': False, 'source_review_passed': False, 'scope': scope,
        'gpu_uuid': worker.GPU5_UUID, 'policy': worker.POLICY,
        'source_sha256': pins, 'worker_sha256': pins[str(worker_path)],
        'environment': {'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'},
        'decision': 'Native and candidate FW/BW accuracy at32768 on identical represented inputs, with all sparseincoming K/V fan-in; not fullmodel or trainingquality',
        'scope_limits': ['Synthetic inputs; no capturedmodel or priorfixture claim.',
            'Two FP32 reference methods and spread are an uncertainty screen, not a certified absolute oracle.',
            'All strict failures retained; reference spread never increases numerical tolerance.',
            'Candidate full32768 FW/VJP, native/reference16queryrows; incoming zero elsewhere.',
            'No optimizer/rollout/reward/quality/fullcycle/performance promotion.']}
    path = HERE / (PREFIX + 'numerical-' + scope + '-PREP-v1.json')
    with path.open('x') as stream:
        json.dump(proposal, stream, indent=2)
        stream.write('\n')
    proposals.append(str(path))
report = {'schema': 'small_GRPO32K_sparse_reference_source_preparation_v1', 'passed': True,
    'GPU_calls': 0, 'framework_imports': 0, 'model_header_tensor_DSO_payload_reads': 0,
    'CPU_affinity': sorted(os.sched_getaffinity(0)), 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    'wall_seconds': time.monotonic() - began, 'source_read_bytes': source_bytes,
    'proposals': proposals, 'dispatch_allowed': False, 'source_sha256': pins,
    'reference_storage_bound_bytes': 8 * 16 * 32768 * 4,
    'reference_method': 'FP32autograd plus analytic FP32head-fanin; BF16representedQKV/incoming identical; entireK/V gradients retained',
    'predeclared_tolerance_reference': 'Earlier e2b_query_tiled_attention_readout_resume_20261008.py strictBF16 coordinate andeachrow contract; newFP32oracle resolution precondition doesnotrelax it',
    'retained_input_authority_available': False,
    'reason_for_new_synthetic_fixture': 'Existing32Kfit retained geometry/seed/finite receipts, not original modelcaptured32768QKV; shorter sourcefixtures do not supply32768span.',
    'full_model_or_original_GRPO_qualified': False}
with (HERE / (PREFIX + 'numerical-proof-v1.json')).open('x') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
print(json.dumps({key: value for key, value in report.items() if key != 'source_sha256'}))
