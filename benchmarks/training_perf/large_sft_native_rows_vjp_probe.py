"""Screen native MLP VJPs at larger M, using repeated retained BF16 rows.

Repeated rows are a geometry proxy, not a capture of another training tile.
Every coordinate uses the fixed FP64 gates; no model or MFU qualification.
"""
import argparse
import gc
import os
from pathlib import Path
import time

try:
    from . import large_sft_dense_linear_probe as parent
except ImportError:
    import large_sft_dense_linear_probe as parent

base = parent.base


def run(plan, output):
    assert plan['policy'] == parent.POLICY and plan['physical_gpu'] in (2, 5)
    for path, digest in plan['source_sha256'].items():
        assert base.sha(path) == digest, path
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[plan['physical_gpu']]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid).lower().removeprefix('gpu-') == UUIDS[plan['physical_gpu']].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/properties.total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py', 'native_rows_decode')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    cases = []
    def publish():
        base.write(output/'result.json', dict(schema='large_sft_native_rows_vjp_screen_v1',
            cases=cases, policy=plan['policy'], physical_gpu=plan['physical_gpu'],
            runtime_uuid=str(properties.uuid), source_sha256=plan['source_sha256'],
            complete=len(cases) == len(plan['captures'])*4,
            passed=bool(cases) and all(c['passed'] for c in cases),
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            seconds=time.monotonic()-started, MFU_qualified=False,
            training_quality_qualified=False, scope=__doc__))
    for path in plan['captures']:
        capture = base.read(path)
        assert base.sha(capture['path']) == capture['sha256']
        spec = capture['spec']
        assert '.mlp.' in spec['stem']
        stamp = Path(spec['path']).stat()
        assert [stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns] == spec['checkpoint_stat']
        retained = load_file(capture['path'])['incoming'].cuda()
        with safe_open(spec['path'], framework='pt', device='cpu') as reader:
            packed = reader.get_tensor(spec['stem']+'.weight_packed').cuda()
            scales = reader.get_tensor(spec['stem']+'.weight_scale').cuda()
        weight = decode.decode_weight(packed, scales)
        native1024 = None
        for rows in (retained.shape[0], 1024, 2048, 4096):
            assert time.monotonic()-started < 160
            incoming = retained.repeat((rows+retained.shape[0]-1)//retained.shape[0], 1)[:rows].contiguous()
            value = incoming@weight
            reference = incoming.double()@weight.double()
            check = metrics.metric(torch, value, reference)
            passed = (check['finite'] and check['relative_L2'] <= .005
                and check['max_representation_excess_over_RMS'] <= .02
                and check['significant_outlier_count'] == 0)
            zero_pass = not bool((torch.zeros_like(incoming)@weight).count_nonzero())
            del value, reference
            timing = parent.timed(torch, lambda: incoming@weight)
            if rows == 1024:
                native1024 = timing['median_seconds']
            cases.append(dict(capture=path, capture_sha256=capture['sha256'],
                layer=spec['layer'], stem=spec['stem'], rows=rows,
                retained_rows=retained.shape[0], repeated_rows_proxy=rows != retained.shape[0],
                comparison_FP64=check, zero_incoming_pass=zero_pass,
                passed=passed and zero_pass, timing=timing,
                speedup_per_row_vs_1024=(native1024*rows/1024/timing['median_seconds']) if native1024 else None))
            del incoming
            publish()
        del retained, packed, scales, weight
        gc.collect()
        torch.cuda.empty_cache()
    publish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(base.read(args.plan), args.output)
