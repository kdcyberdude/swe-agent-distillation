"""Tiny stdlib source/interface guard proof; no CUDA or fixture payload reads."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import e2b_gelu_product_operation_resume_20261008 as worker

HERE = Path(__file__).resolve().parent
checks = []


def check(value, label):
    assert value, label
    checks.append(label)


def rejected(function, label):
    try:
        function()
    except (ValueError, KeyError, FileNotFoundError):
        checks.append(label)
    else:
        raise AssertionError(label)


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    prep = HERE / 'e2b-gelu-product-resume-20261008-preparation-v1.json'
    plan = json.loads(prep.read_text())
    result = subprocess.run([sys.executable, str(Path(worker.__file__)), '--plan', '/missing', '--output', '/missing'],
        text=True, capture_output=True, check=True, timeout=5)
    check(json.loads(result.stdout)['fixture_payload_reads'] == 0, 'defaultoff reads no plan/fixtures/framework')
    rejected(lambda: worker.admitted(plan), 'held preparation rejects before framework/fixture hash')
    tree = ast.parse(Path(plan['candidate']).read_text())
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_forward')
    assignments = {n.targets[0].id: ast.unparse(n.value) for n in kernel.body if isinstance(n, ast.Assign)}
    check(assignments['activation16'] == 'activation32.to(tl.bfloat16)', 'explicit intermediate BF16 A rounding source')
    check(assignments['product32'] == 'activation16.to(tl.float32) * up', 'product consumes represented rounded BF16 A')
    check(assignments['cube'] == 'x * x * x', 'original left-associated FP32 cube order')
    stores = [ast.unparse(n) for n in kernel.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
    check('tl.store(A + index, activation16, valid)' in stores and 'tl.store(Z + index, product32, valid)' in stores,
        'both A and Z output stores remain observable')
    cube_native = Path(plan['primary_math']['GELU']['local']).read_text()
    check('using opmath_t = at::opmath_type<scalar_t>;' in cube_native and 'c10::cuda::compat::tanh(inner)' in cube_native,
        'pinned primary native FP32-opmath tanh branch')
    check('return ::tanhf(x);' in Path(plan['primary_math']['CUDA_tanh']['local']).read_text(), 'pinned float CUDA tanhf dispatch')
    f32 = lambda x: struct.unpack('<f', struct.pack('<f', x))[0]
    check(plan['primary_math']['kBeta_FP32'] == f32(math.sqrt(2) * 2 / math.sqrt(math.pi) * .5)
        and plan['primary_math']['kKappa_FP32'] == f32(.044715), 'both original constexpr FP32 constants exact')
    calls = []
    class Operand:
        dtype = 'BF16'
        is_cuda = True
        device = 'cuda:0'
        shape = (1, 7892, 6144)
        requires_grad = False
        def is_contiguous(self): return True
        def numel(self): return 48488448
    class FakeKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append((grid, args, kwargs))
    allocations = []
    def allocate(value):
        result = Operand()
        allocations.append(result)
        return result
    forward = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    namespace = {'torch': SimpleNamespace(bfloat16='BF16', empty_like=allocate),
        'triton': SimpleNamespace(cdiv=lambda n, b: (n + b - 1) // b),
        'SHAPE': (1, 7892, 6144), '_forward': FakeKernel()}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), '<source-only-forward-interface>', 'exec'), namespace)
    a, z = namespace['forward'](Operand(), Operand())
    check(a is allocations[0] and z is allocations[1] and a is not z, 'interface returns two fresh ordered outputs')
    check(calls[0][0] == (47352,) and calls[0][1][-2:] == (48488448, 1024)
        and calls[0][2] == {'num_warps': 4, 'enable_fp_fusion': True}, 'positive exact geometry and prospective launch parameters')
    for field, value in [('dtype', 'F32'), ('is_cuda', False), ('device', 'cuda:1'), ('shape', (1, 1, 6144)), ('requires_grad', True)]:
        operand = Operand()
        setattr(operand, field, value)
        rejected(lambda: namespace['forward'](Operand(), operand), 'unsupported operand ' + field + ' rejects')
    noncontiguous = Operand()
    noncontiguous.is_contiguous = lambda: False
    rejected(lambda: namespace['forward'](noncontiguous, Operand()), 'noncontiguous interface requires explicit packing')
    class Activation:
        def __mul__(self, up): return ('BF16_activation_product', self, up)
    activation, up = Activation(), object()
    fake_torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(
        gelu=lambda gate, approximate: activation if approximate == 'tanh' else None)))
    a, z = worker.native_forward(fake_torch, object(), up)
    check(a is activation and z == ('BF16_activation_product', activation, up), 'native API product consumes actual returned activation')
    capture_path = plan['capture_admission']['path']
    capture = json.loads(Path(capture_path).read_text())
    with tempfile.TemporaryDirectory() as temporary:
        synthetic = copy.deepcopy(plan)
        synthetic['dispatch_admitted'] = True
        synthetic['capture_job'] = str(Path(temporary) / 'capture')
        fixture = Path(synthetic['capture_job']) / 'worker/rank2.mlp-mul.safetensors'
        fixture.parent.mkdir(parents=True)
        header = b'{"tiny_synthetic_header_only":true}'
        fixture.write_bytes(struct.pack('<Q', len(header)) + header)
        synthetic['fixture'] = {'path': str(fixture), 'sha256': worker.sha(fixture),
            'header_sha256': hashlib.sha256(header).hexdigest()}
        modified = copy.deepcopy(capture)
        modified['capture'] = synthetic['capture_job']
        modified['fixture'].update(path=str(fixture), file_sha256=synthetic['fixture']['sha256'],
            header_sha256=synthetic['fixture']['header_sha256'], bytes=fixture.stat().st_size)
        modified['evidence_sha256'] = {}
        original_sha = worker.sha
        def synthetic_sha(path):
            if str(path) == synthetic['capture_admission']['path']:
                return synthetic['capture_admission']['sha256']
            return original_sha(path)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': worker.UUID}), patch.object(worker.os, 'sched_getaffinity', return_value={36, 37}), \
                patch.object(worker, 'sha', side_effect=synthetic_sha), patch.object(worker, 'read', return_value=modified):
            check(worker.admitted(synthetic)['case']['shape'] == worker.SHAPE,
                'full pre-framework synthetic source/device/capture/header admission')
            for field, value in [('uuid', 'foreign'), ('GPU_capability', [12, 0]), ('comparison_policy', 'tolerant'), ('forward_only', False)]:
                bad = copy.deepcopy(synthetic)
                bad[field] = value
                rejected(lambda: worker.admitted(bad), 'prospective ' + field + ' contract differs rejects')
            bad = copy.deepcopy(synthetic)
            bad['fixture']['header_sha256'] = '0' * 64
            rejected(lambda: worker.admitted(bad), 'unreviewed fixture/header pin rejects')
    check('torch' not in sys.modules and 'triton' not in sys.modules and 'numpy' not in sys.modules,
        'no framework/compiler/GPU or actual payload imports')
    report = {'schema': 'e2b_gelu_product_CPU_source_interface_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'worker_sha256': worker.sha(worker.__file__), 'kernel_sha256': worker.sha(plan['candidate']),
        'preparation_sha256': worker.sha(prep), 'proof_source_sha256': worker.sha(__file__),
        'seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'actual_fixture_payload_reads': 0,
        'GPU_calls': 0, 'framework_imports': 0, 'candidate_compilations': 0,
        'scope': 'Static FP32 constants/formula/BF16 boundary plus fake tensor interface/launch guards and tiny synthetic header admission. CUDA tanhf/contraction/native output equality are NOT proved; full A/Z byte screen and independent compiler/readout are required.'}
    output = HERE / 'e2b-gelu-product-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'path': str(output), 'sha256': worker.sha(output), 'checks': len(checks)}))


if __name__ == '__main__':
    main()
