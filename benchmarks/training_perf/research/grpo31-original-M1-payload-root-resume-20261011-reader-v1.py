"""Default-off, one retained M1 payload read; no model or GPU execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import time

ENTRY = Path(__file__).resolve()
SHAPES = [[1, 5376], [1, 43008], [1, 21504], [1, 5376]]


def read(ref, cap):
    p = Path(ref['path'])
    assert p.is_absolute() and p.resolve() == p and not p.is_symlink()
    st = p.stat()
    assert 0 < st.st_size == ref['bytes'] <= cap
    def identity(s): return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    with p.open('rb') as f:
        assert identity(os.fstat(f.fileno())) == identity(st)
        raw = f.read(st.st_size+1)
        assert identity(os.fstat(f.fileno())) == identity(st)
    assert identity(p.stat()) == identity(st) and len(raw) == ref['bytes']
    assert hashlib.sha256(raw).hexdigest() == ref['sha256']
    return raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='store_true')
    p.add_argument('--cost', type=Path)
    p.add_argument('--cost-sha256')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if not args.run:
        print('{"default_off":true,"payload_bytes_read":0}')
        return
    assert os.sched_getaffinity(0) == {46} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[n] == '1' for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                            'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (2**30,)*2)
    assert args.cost and args.cost.is_absolute() and args.cost_sha256
    assert args.output and args.output.is_absolute() and not args.output.exists()
    began = time.monotonic()
    cost = json.loads(read(dict(path=str(args.cost), bytes=args.cost.stat().st_size,
                               sha256=args.cost_sha256), 65536))
    assert cost['approved'] is True and cost['reader_sha256'] == hashlib.sha256(ENTRY.read_bytes()).hexdigest()
    assert cost['limits'] == dict(CPU=46, threads=1, RAM_bytes=2**30, wall_seconds=60,
                                  payload_bytes=161662, metadata_bytes=2**20, output_bytes=65536)
    closed = json.loads(read(cost['closed_metadata'], 65536))
    assert closed['passed'] is True and closed['native_capture_metadata_closed'] is True
    assert closed['payload_reads'] == 0 and closed['capture_binary']['bytes'] == 161662
    capture = json.loads(read(closed['metadata_evidence']['capture'], 65536))
    assert capture['binary'] == closed['capture_binary']
    assert capture['metadata']['shapes'] == SHAPES and capture['metadata']['dtype'] == 'bfloat16'
    assert capture['metadata']['device_flags_after_join'] == [1, 1]
    config = json.loads(read(cost['model_config'], 65536))
    assert config['text_config']['hidden_activation'] == 'gelu_pytorch_tanh'
    import numpy as np
    # This is the only payload open/read; header and arrays are decoded in memory.
    raw = read(capture['binary'], 161662)
    length = struct.unpack_from('<Q', raw)[0]
    expected = json.dumps(capture['metadata'], sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode()
    assert length == len(expected) == closed['binary_header_bytes'] and raw[8:8+length] == expected
    assert len(raw)-8-length == 150528
    offset, reports, tensors = 8+length, [], []
    for name, shape in zip(('gate_up_input', 'gate_up_output', 'activation_down_input', 'down_output'), SHAPES):
        count = math.prod(shape)
        bits = np.frombuffer(raw, dtype='<u2', count=count, offset=offset)
        x = (bits.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        finite = np.isfinite(x)
        f = x[finite]
        reports.append(dict(name=name, shape=shape, represented_dtype='BF16',
                            finite_count=int(finite.sum()), nan=int(np.isnan(x).sum()),
                            positive_inf=int(np.isposinf(x).sum()), negative_inf=int(np.isneginf(x).sum()),
                            finite_min=float(f.min()) if f.size else None,
                            finite_max=float(f.max()) if f.size else None,
                            finite_abs_p50_p95_p99_max=[float(n) for n in np.quantile(np.abs(f), [.5,.95,.99,1], method='nearest')] if f.size else None))
        tensors.append(x)
        offset += count*2
    assert offset == len(raw)
    result = dict(schema='grpo31_original_M1_retained_payload_diagnostic_v1', passed=True,
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  closed_metadata=cost['closed_metadata'], payload=capture['binary'],
                  payload_read_count=1, payload_bytes_read=len(raw), independent_payload_SHA=True,
                  header_exactly_matches_admitted_capture=True, represented_tensor_bytes=150528,
                  finite_actual_operands=all(r['finite_count'] == math.prod(r['shape']) for r in reports),
                  tensor_reports=reports, numerical_qualified=False, calibration_qualified=False,
                  fit_qualified=False, whole_GRPO_cycle_qualified=False, gain_qualified=False,
                  HTTP_response_content_independently_retained=False,
                  scope='Native original selected-layer M1 replay snapshot only; no GEMM oracle, performance measurement or complete cycle.',
                  elapsed_seconds=time.monotonic()-began,
                  peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if result['finite_actual_operands']:
        gate, up = np.split(tensors[1], 2, axis=-1)
        with np.errstate(over='ignore', invalid='ignore'):
            reference = np.float32(.5)*gate*(np.float32(1)+np.tanh(
                np.float32(.7978845608028654)*(gate+np.float32(.044715)*gate*gate*gate)))*up
        diagnostic = dict(scope='FP32 mathematical tanh-GELU/product on the same represented native gate/up output; CUDA intermediate/FMA boundaries unverified',
                          model_config=cost['model_config'], absolute_reference_for_GEMM=False,
                          qualification_tolerance=None, numerical_qualified=False,
                          FP32_reference_finite=bool(np.isfinite(reference).all()))
        if diagnostic['FP32_reference_finite']:
            half_difference = tensors[2]*np.float32(.5)-reference*np.float32(.5)
            scale = float(np.abs(half_difference).max()) or 1.
            scaled = half_difference/scale
            diagnostic.update(max_abs_difference=float(np.abs(half_difference).max())*2,
                              rms_difference=float(np.sqrt(np.mean(scaled*scaled, dtype=np.float32)))*scale*2,
                              abs_error_p50_p95_p99_max=[float(n)*2 for n in np.quantile(np.abs(half_difference), [.5,.95,.99,1], method='nearest')])
        result['activation_diagnostic'] = diagnostic
    encoded = (json.dumps(result, indent=2, allow_nan=False)+'\n').encode()
    assert len(encoded) <= 65536
    with args.output.open('xb') as f:
        f.write(encoded)
    args.output.chmod(0o444)
    print(json.dumps({k: result[k] for k in ('passed', 'payload_read_count', 'payload_bytes_read',
                                           'finite_actual_operands', 'elapsed_seconds')}))


if __name__ == '__main__':
    main()
