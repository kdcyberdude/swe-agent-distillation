"""Two complete CPU FP64 rows; actual screen and older saved Y stay distinct."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-sft-window-attention-'
PREP = HERE / (PREFIX + 'PREP-v1.json')
RESULT = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-window8166-AD102-v1/worker/local8166.result.json'
OUT = HERE / (PREFIX + 'sparse-CPUreference-v1.json')
RESULT_SHA = '6d5d901b6b3b1cd2fc9fef9bcbe09bb88150592c9a5648d97b2f3a0c10dbcd8e'
ROWS = (639, 7983)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def run():
    if os.sched_getaffinity(0) != {43} or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU43 and empty CUDA visibility required')
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise ValueError('Single-thread CPU reference required')
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.alarm(60)
    began = time.monotonic()
    import numpy as np
    prep = json.loads(PREP.read_text())
    result = json.loads(RESULT.read_text())
    if sha(RESULT) != RESULT_SHA or result['status'] != 'accuracy_held':
        raise ValueError('Exact closed held result required')
    payload = Path(prep['fixture_payload']['path'])
    before = stat(payload)
    if before != prep['fixture_stable_stat'][str(payload)]:
        raise ValueError('Retained payload stat changed; do not silently reread new inputs')
    ranges = []
    fd = os.open(payload, os.O_RDONLY)
    try:
        size = struct.unpack('<Q', os.pread(fd, 8, 0))[0]
        if not 0 < size <= 65536:
            raise ValueError('Bounded Safetensors header')
        header_bytes = os.pread(fd, size, 8)
        header = json.loads(header_bytes)
        if {k:v for k,v in header.items() if k != '__metadata__'} != prep['fixture_header']:
            raise ValueError('Exact retained BF16 geometry/offsets')
        base = 8 + size

        def read(name, offset, count, shape):
            entry = header[name]
            lo, hi = entry['data_offsets']
            start, length = base + lo + 2 * offset, 2 * count
            if entry['dtype'] != 'BF16' or offset < 0 or lo + 2 * (offset + count) > hi:
                raise ValueError('Bounded BF16 byte range')
            raw = os.pread(fd, length, start)
            if len(raw) != length:
                raise ValueError('Short retained byte range')
            ranges.append(dict(tensor=name, file_offset=start, bytes=length,
                sha256=hashlib.sha256(raw).hexdigest()))
            bits = np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16
            return bits.view(np.float32).astype(np.float64).reshape(shape)

        def bf16(array):
            # Exact finite float32->BF16 round-to-nearest-even, then widen.
            a = np.asarray(array, dtype=np.float32)
            if not np.isfinite(a).all():
                raise ValueError('Finite proxy arithmetic required')
            u = a.view(np.uint32)
            rounded = ((u + np.uint32(0x7fff) + ((u >> 16) & 1)) >> 16) << 16
            return rounded.view(np.float32).astype(np.float64)

        def reference(q, k, v, g, dtype):
            q, k, v, g = (x.astype(dtype) for x in (q, k, v, g))
            scores = q @ k.T
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            p = weights / weights.sum(axis=1, keepdims=True)
            y = p @ v
            dp = g @ v.T
            delta = (dp * p).sum(axis=1, keepdims=True)
            dq = (p * (dp - delta)) @ k
            return y.astype(np.float64), dq.astype(np.float64), p.astype(np.float64), dp.astype(np.float64)

        rows = []
        for position in ROWS:
            lo = max(0, position - 511)
            length = position + 1 - lo
            q = np.stack([read('query', (head * 8166 + position) * 256, 256, (256,)) for head in range(8)])
            k = read('key', lo * 256, length * 256, (length, 256))
            v = read('value', lo * 256, length * 256, (length, 256))
            g = read('upstream_gradient', position * 2048, 2048, (8, 256))
            saved_y = read('output', position * 2048, 2048, (8, 256))
            mask = read('mask', position * 8166 + lo, length, (length,))
            if not np.all(mask == 0) or not all(np.isfinite(x).all() for x in (q,k,v,g,saved_y)):
                raise ValueError('Actual complete causal window/finite operands')
            y, dq, p, dp = reference(q, k, v, g, np.float64)
            y32, dq32, _, _ = reference(q, k, v, g, np.float32)
            delta_exact = (dp * p).sum(axis=1, keepdims=True)
            delta_saved = (g * saved_y).sum(axis=1, keepdims=True)
            dq_saved = (p * (dp - delta_saved)) @ k
            dq_saved_packed = bf16((bf16(p * (dp - delta_saved))) @ k)
            scores = q @ k.T
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            y_packed_probability = bf16(bf16(p) @ v)
            y_packed_exponential = bf16((bf16(weights) @ v) / weights.sum(axis=1, keepdims=True))
            actual = []
            for family, metrics in result['comparisons_to_FP32'].items():
                for item in metrics['dQ']['largest32_absolute_errors']:
                    head, remainder = divmod(item['flat_index'], 8166 * 256)
                    query, coordinate = divmod(remainder, 256)
                    if query != position or item['absolute_delta'] <= item['bound']:
                        continue
                    fp64 = float(dq[head,coordinate]); test = item['test']
                    actual.append(dict(family=family, head=head, coordinate=coordinate, **item,
                        CPU_FP64=fp64, CPU_FP32=float(dq32[head,coordinate]),
                        actual_FP32_oracle_minus_FP64=item['reference']-fp64,
                        actual_test_minus_FP64=test-fp64,
                        original_bound_unchanged=item['bound'],
                        saved_Y_delta_only_FP64=float(dq_saved[head,coordinate]),
                        saved_Y_delta_and_dS_BF16_proxy=float(dq_saved_packed[head,coordinate])))
            forward = []
            for index in result['comparisons_to_FP32']['native']['Y']['first32_outlier_flat_indices']:
                query, remainder = divmod(index,2048); head, coordinate = divmod(remainder,256)
                if query == position:
                    val = float(y[head,coordinate])
                    forward.append(dict(flat_index=index, head=head, coordinate=coordinate, CPU_FP64=val,
                        CPU_FP32=float(y32[head,coordinate]), saved_fixture_Y=float(saved_y[head,coordinate]),
                        saved_fixture_minus_FP64=float(saved_y[head,coordinate])-val,
                        normalized_P_BF16_proxy=float(y_packed_probability[head,coordinate]),
                        unnormalized_exp_BF16_proxy=float(y_packed_exponential[head,coordinate]),
                        actual_screen_native_or_window_value=None,
                        actual_screen_FP32_value=None,
                        reason='Actual screen records this outlier index only; saved fixture Y is an older native diagnostic.'))
            rows.append(dict(query_position=position, causal_key_positions=[lo,position+1], heads=8, D=256,
                complete_Y_and_dQ_rows=True, finite=True,
                CPU_FP32_minus_FP64_max_abs_Y=float(np.max(np.abs(y32-y))),
                CPU_FP32_minus_FP64_max_abs_dQ=float(np.max(np.abs(dq32-dq))),
                saved_Y_minus_FP64_max_abs=float(np.max(np.abs(saved_y-y))),
                exact_softmax_delta_vs_g_dot_Y_max_abs=float(np.max(np.abs(delta_exact-(g*y).sum(axis=1,keepdims=True)))),
                saved_Y_delta_minus_exact_by_head=(delta_saved-delta_exact).flatten().tolist(),
                actual_dQ_outlier_coordinates=actual, recorded_Y_outlier_indices=forward))
    finally:
        os.close(fd)
    if stat(payload) != before or sum(x['bytes'] for x in ranges) > 1100000:
        raise ValueError('Stable retained input and bounded sparse reads')
    if any(name in sys.modules for name in ('torch','triton','transformers','pynvml')):
        raise ValueError('No GPU/framework imports')
    report = dict(schema='small_window_sparse_CPU_FP64_reference_v1', CPU=43, seconds=time.monotonic()-began,
        memory_limit_bytes=512*2**20, deadline_seconds=60, CPU_BLAS_threads=1,
        source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        actual_result=dict(path=str(RESULT),sha256=RESULT_SHA),
        PREP=dict(path=str(PREP),sha256=sha(PREP)),
        retained_payload=dict(path=str(payload),stable_stat=before,header_bytes=size,
            header_sha256=hashlib.sha256(header_bytes).hexdigest(),
            prior_root_and_worker_full_sha256=result['fixture_payload_sha256'],full_payload_rehash=False),
        payload_range_bytes=sum(x['bytes'] for x in ranges), ranges=ranges, rows=rows,
        higher_precision='CPU FP64 complete causal-softmax Y and exact first-order dQ VJP on represented BF16 inputs/incoming.',
        packing_proxies='Controlled BF16 RNE hypotheses, not an implementation reconstruction; installed kernel intermediate/order identity unknown.',
        original_accuracy_held=True, acceptance_bounds_changed=False, whole_tensor_error_or_dK_dV_qualified=False,
        training_or_current32K_performance_qualified=False, GPU_calls=0, torch_imported=False)
    with OUT.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(readout=str(OUT),sha256=sha(OUT),seconds=report['seconds'],payload_range_bytes=report['payload_range_bytes'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.run:
        run()
    else:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
