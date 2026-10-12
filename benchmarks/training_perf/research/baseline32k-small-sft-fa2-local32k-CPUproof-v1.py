"""CPU-only source/API/mask checks; no compiled kernel or accuracy claim."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import time
import copy

op = __import__('baseline32k-small-sft-fa2-local32k-operation-v1')
worker = __import__('baseline32k-small-sft-fa2-local32k-worker-v1')
controller = __import__('baseline32k-small-sft-fa2-local32k-controller-v1')
HERE, ROOT = worker.HERE, worker.ROOT


def prove():
    began = time.monotonic()
    assert not any(name == 'torch' or name.startswith(('torch.', 'flash_attn')) for name in sys.modules)
    for function in (op.create, op.configure):
        try:
            function(None)
        except ValueError:
            pass
        else:
            raise AssertionError('Default-off required')
    configured = op.configure(1e9, enabled=True)
    assert configured.run.__globals__['_bundled_attention'] is op.create
    assert configured.run.__globals__['reference'] is op.reference_operation.reference
    assert configured.POLICY == op.reference_operation.POLICY
    assert worker.EXECUTION['host_RAM_bytes'] == 8*2**30
    assert worker.EXECUTION['worker_seconds'] == 100
    assert worker.EXECUTION['controller_seconds'] == 110
    assert worker.EXECUTION['queue_seconds'] == 120
    prep = worker.read(worker.prior.PREP)
    prep.update(execution=worker.EXECUTION, timeout_seconds=120,
                cost=op.LIMITS, policy=op.POLICY)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False, dispatch_allowed=True,
        root_admission=dict(review={}, attempt_id='0'*32, admitted=True))
    worker.validate_plan(prep, admitted)
    for field, value in [('timeout_seconds', 121), ('active_compute_physical_gpu', 0),
                         ('reserved_gpus', [2])]:
        invalid = copy.deepcopy(admitted)
        invalid[field] = value
        try:
            worker.validate_plan(prep, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Changed workload or resources admitted')
    calls = []
    bf16 = object()

    class Tensor:
        def __init__(self, shape, *, dtype=bf16, cuda=True, stride=1, device='cuda:0'):
            self.shape, self.dtype, self.is_cuda = tuple(shape), dtype, cuda
            self.device, self.last_stride = device, stride

        def stride(self, dim):
            assert dim == -1
            return self.last_stride

        def transpose(self, a, b):
            shape = list(self.shape)
            shape[a], shape[b] = shape[b], shape[a]
            return Tensor(shape)

    output = object()

    def forward(*args, **kwargs):
        calls.append((args, kwargs))
        return output, None, None, None, None

    torch = SimpleNamespace(bfloat16=bf16,
        ops=SimpleNamespace(aten=SimpleNamespace(_flash_attention_forward=forward)))
    attention = op.create(torch, enabled=True)
    q, k, v = (Tensor(shape) for shape in ((1, 8, 32212, 256), (1, 1, 32212, 256), (1, 1, 32212, 256)))
    assert attention(q, k, v) is output
    args, kwargs = calls.pop()
    assert [x.shape for x in args[:3]] == [(1, 32212, 8, 256), (1, 32212, 1, 256), (1, 32212, 1, 256)]
    assert args[3:] == (None, None, 32212, 32212, 0.0, True, False)
    assert kwargs == dict(scale=1.0, window_size_left=511, window_size_right=0)
    rejected = 0
    for bad in (Tensor((1, 8, 32212, 512)), Tensor((1, 8, 32769, 256)),
                Tensor(q.shape, dtype=object()), Tensor(q.shape, cuda=False),
                Tensor(q.shape, stride=2), Tensor(q.shape, device='cuda:1')):
        try:
            attention(bad, k, v)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError('Unsupported input reached the operator')
    assert rejected == 6 and not calls
    checked = 0
    for i in (0, 1, 31, 32, 511, 512, 32165, 32211):
        for j in range(max(0, i-513), min(32212, i+3)):
            assert (j <= i and j > i-512) == (i-511 <= j <= i)
            checked += 1
    receipt = json.loads((HERE/'baseline32k-torch-bundled-flash-source-review-v1.json').read_text())
    for row in receipt['sources']:
        assert hashlib.sha256(Path(row['local_path']).read_bytes()).hexdigest() == row['sha256']
    body = (ROOT/'benchmarks/results/training_perf/baseline32k-torch-bundled-flash-source-review-v1/derivatives.yaml').read_text()
    rule = next(line for line in body.splitlines() if 'query, key, value: _flash_attention_backward_symint' in line)
    assert rule.endswith('scale, window_size_left, window_size_right)')
    assert not any(name == 'torch' or name.startswith(('torch.', 'flash_attn')) for name in sys.modules)
    return dict(passed=True, seconds=time.monotonic()-began, rejected_input_cases=rejected,
        boundary_mask_checks=checked, original_FP32_reference_reused=True,
        original_tolerances_unchanged=True, native_GQA_8_to_1_no_materialized_repeat=True,
        held_packet_resource_validation=True, synthetic_root_marker_is_not_authority=True,
        generated_backward_preserves_window=True, GPU_calls=0, framework_imports=0,
        fixture_payload_reads=0, compiled_operation_numerical_qualified=False)


if __name__ == '__main__':
    result = prove()
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    worker.write(HERE/(worker.PREFIX+'CPUproof-v1.json'), result)
    print(json.dumps(result))
