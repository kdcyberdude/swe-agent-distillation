"""Tiny synthetic compiler-boundary/header/fullbyte proof; no actual job reads."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

import e2b_gelu_product_readout_v2_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
IR = '''tt.func @_forward(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>) {
 %gptr = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
 %uptr = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
 %aptr = tt.splat %arg2 : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
 %zptr = tt.splat %arg3 : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
 %g = tt.load %gptr : tensor<4x!tt.ptr<bf16>>
 %u = tt.load %uptr : tensor<4x!tt.ptr<bf16>>
 %g32 = arith.extf %g : tensor<4xbf16> to tensor<4xf32>
 %gelu = arith.mulf %g32, %g32 : tensor<4xf32>
 %a16 = arith.truncf %gelu : tensor<4xf32> to tensor<4xbf16>
 %a32 = arith.extf %a16 : tensor<4xbf16> to tensor<4xf32>
 %u32 = arith.extf %u : tensor<4xbf16> to tensor<4xf32>
 %z32 = arith.mulf %a32, %u32 : tensor<4xf32>
 %z16 = arith.truncf %z32 : tensor<4xf32> to tensor<4xbf16>
 tt.store %aptr, %a16 : tensor<4x!tt.ptr<bf16>>
 tt.store %zptr, %z16 : tensor<4x!tt.ptr<bf16>>
}'''


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    checks = []
    def rejected(call, label):
        try:
            call()
        except (ValueError, KeyError):
            checks.append(label)
        else:
            raise AssertionError(label)
    output = subprocess.run([sys.executable, reader.__file__, '--plan', '/missing'],
        check=True, text=True, capture_output=True, timeout=5)
    assert json.loads(output.stdout)['actual_output_reads'] == 0
    checks.append('defaultoff opens no plan/output/arrays/compiler artifacts')
    assert reader.ir_boundary(IR)['activation_BF16_SSA'] == '%a16'
    checks.append('actual TTIR-style BF16 A store and dependent FP32 product path admitted')
    named = IR
    for index, name in enumerate(('G', 'U', 'A', 'Z')):
        named = named.replace('%arg' + str(index), '%' + name)
    assert reader.ir_boundary(named)['ordered_BF16_pointer_arguments'] == ['%G', '%U', '%A', '%Z']
    checks.append('named actual Triton ordered pointer signature derives A/U/Z operands')
    nested = named.replace('%Z: !tt.ptr<bf16>', '%Z: !tt.ptr<bf16> loc(unknown)')
    assert reader.ir_boundary(nested)['ordered_BF16_pointer_arguments'] == ['%G', '%U', '%A', '%Z']
    checks.append('nested signature location parentheses retained without premature signature split')
    for bad, label in [(IR.replace('%arg3: !tt.ptr<bf16>', '%arg3: !tt.ptr<f32>'), 'four BF16 pointers mandatory'),
        (IR.replace('%arg3: !tt.ptr<bf16>', '%arg3: !tt.ptr<bf16>, %N: i32'), 'unreviewed extra scalar argument rejects'),
        (IR + '\n tt.func @_forward(%other: !tt.ptr<bf16>) {}', 'multiple entry signatures reject')]:
        rejected(lambda: reader.ir_boundary(bad), label)
    for bad, label in [(IR.replace('%z32 = arith.mulf %a32', '%z32 = arith.mulf %gelu'), 'product bypasses rounded activation rejects'),
        (IR.replace('%a16 = arith.truncf', '%a16 = arith.extf'), 'A has no FP32 to BF16 truncation rejects'),
        (IR.replace('tt.store %aptr, %a16', 'tt.store %aptr, %gelu'), 'A store returns FP32 GELU path rejects'),
        (IR.replace('%z32 = arith.mulf %a32, %u32', '%z32 = arith.mulf %a32, %g32'), 'product uses wrong original operand rejects'),
        (IR + '\n tt.store %aptr, %a16', 'duplicate output store rejects'),
        (IR + '\n %a16 = arith.truncf %gelu', 'duplicate SSA definition rejects')]:
        rejected(lambda: reader.ir_boundary(bad), label)
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / 'tiny.safetensors'
        names = sorted(reader.OUTPUTS)
        def fixture(values):
            header = {name: {'dtype': 'BF16', 'shape': [1, 2], 'data_offsets': [4 * i, 4 * i + 4]} for i, name in enumerate(names)}
            raw = json.dumps(header).encode()
            path.write_bytes(struct.pack('<Q', len(raw)) + raw + b''.join(struct.pack('<HH', *values[name]) for name in names))
        values = {name: [0x3f80, 0x8000] for name in names}
        fixture(values)
        result = reader.scan(path, reader.OUTPUTS, reader.OUTPUTS, shape=[1, 2])
        assert all(t['finite'] and t['elements'] == 2 for t in result['tensors'].values())
        checks.append('unchanged full streaming BF16 extent/hash/finite helper admits tiny full output')
        old = result['tensors']['candidate.A']['payload_sha256']
        values['candidate.A'][1] = 0
        fixture(values)
        result = reader.scan(path, reader.OUTPUTS, reader.OUTPUTS, shape=[1, 2])
        assert result['tensors']['candidate.A']['payload_sha256'] != old
        checks.append('signedzero byte difference retained under exact fullbytes')
        values['candidate.Z'][0] = 0x7f80
        fixture(values)
        result = reader.scan(path, reader.OUTPUTS, reader.OUTPUTS, shape=[1, 2])
        assert not result['tensors']['candidate.Z']['finite']
        checks.append('nonfinite BF16 full output independently detected')
        raw = path.read_bytes()
        path.write_bytes(raw[:-1])
        rejected(lambda: reader.scan(path, reader.OUTPUTS, reader.OUTPUTS, shape=[1, 2]), 'incomplete full payload rejects')
    assert not any(name in sys.modules for name in ('torch', 'triton', 'numpy', 'pynvml'))
    checks.append('stdlib only no actual new payload/metrics/compiler or frameworks read')
    prep = HERE / 'e2b-gelu-product-readout-resume-20261008-preparation-v2.json'
    proof = {'schema': 'e2b_gelu_product_readout_CPU_proof_v2', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'reader_sha256': reader.sha(reader.__file__), 'preparation_sha256': reader.sha(prep),
        'proof_source_sha256': reader.sha(__file__), 'seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'actual_new_result_reads': 0,
        'scope': 'Tiny defaultoff, TTIR BF16 dependency negatives and full BF16 streaming bytes. Actual28pin GPU manifest/archive/runtime/resource admission reviewed by parent separately, not simulated here; real compiler forms and full outputs remain actual readout responsibility.'}
    target = HERE / 'e2b-gelu-product-readout-resume-20261008-CPU-proof-v2.json'
    with target.open('x') as stream:
        json.dump(proof, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'path': str(target), 'sha256': reader.sha(target), 'checks': len(checks)}))


if __name__ == '__main__':
    main()
