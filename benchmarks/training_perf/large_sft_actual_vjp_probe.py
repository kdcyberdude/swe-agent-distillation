"""Full-coordinate FP64 gate on retained actual frozen-linear VJP captures.

Accuracy covers every captured row and coordinate, including zero/sparse and
tiny training gradients. Timing uses the captured<=1024 rows; original larger
M dimensions still require an online timing screen before integration.
"""
import argparse
import gc
import os
from pathlib import Path
import time

try:
    from . import large_sft_two_stage_mm as mm
    from . import large_sft_dense_linear_probe as parent
except ImportError:
    import large_sft_two_stage_mm as mm
    import large_sft_dense_linear_probe as parent

base = parent.base


def run(plan,output):
    assert plan['policy'] == parent.POLICY and plan['physical_gpu'] == 2
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest,path
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[2]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    try:
        from . import large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','actual_vjp_decode')
    output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    rows,seen = [],{}
    def publish():
        base.write(output/'result.json',dict(schema='large_sft_actual_linear_vjp_screen_v1',cases=rows,
            passed=all(r.get('passed',True) for r in rows),policy=parent.POLICY,
            complete=len(rows)==len(plan['captures']),source_sha256=plan['source_sha256'],
            MFU_qualification=False,training_quality_qualified=False,scope=__doc__,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-started))
    for path in plan['captures']:
        assert time.monotonic()-started < 220
        capture = base.read(path)
        assert base.sha(capture['path']) == capture['sha256']
        spec = capture['spec']
        key = (capture['sha256'],spec['path'],spec['stem'])
        if key in seen:
            rows.append(dict(capture=path,reused_identical_case=seen[key],cycle=capture['cycle']))
            continue
        stamp = Path(spec['path']).stat()
        assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns] == spec['checkpoint_stat']
        tensors = load_file(capture['path'])
        incoming = tensors['incoming'].cuda()
        original = tensors['native_gradient'].cuda()
        with safe_open(spec['path'],framework='pt',device='cpu') as reader:
            packed = reader.get_tensor(spec['stem']+'.weight_packed').cuda()
            scales = reader.get_tensor(spec['stem']+'.weight_scale').cuda()
        weight = decode.decode_weight(packed,scales)
        assert list(weight.shape) == spec['shape'] and incoming.shape[1] == weight.shape[0]
        right_scale = mm.operand_scale(torch,weight)
        def candidate():return mm.matmul(torch,incoming,weight,right_scale,tile=(64,128,32))
        actual = candidate()
        native = incoming@weight
        reference = incoming.double()@weight.double()
        checks = {name:metrics.metric(torch,value,reference) for name,value in (
            ('original_returned_gradient_FP64',original),('native_captured_rows_FP64',native),('candidate_FP64',actual))}
        passed = all(m['finite'] and m['relative_L2'] <= .005
            and m['max_representation_excess_over_RMS'] <= .02 and m['significant_outlier_count'] == 0
            for m in checks.values())
        zero = mm.matmul(torch,torch.zeros_like(incoming),weight,right_scale,tile=(64,128,32))
        zero_pass = not bool(zero.count_nonzero())
        nonzero = int(incoming.count_nonzero())
        del reference,actual,native,zero
        timing = dict(native=parent.timed(torch,lambda:incoming@weight),candidate=parent.timed(torch,candidate))
        row = dict(capture=path,cycle=capture['cycle'],layer=spec['layer'],stem=spec['stem'],
            original_incoming_shape=capture['original_shape'],captured_shape=list(incoming.shape),
            accuracy_all_captured_coordinates=True,incoming_nonzero_elements=nonzero,
            incoming_max_absolute=float(incoming.abs().max()),comparisons=checks,zero_incoming_pass=zero_pass,
            passed=passed and zero_pass,timing=timing,
            speedup=timing['native']['median_seconds']/timing['candidate']['median_seconds'])
        seen[key] = len(rows);rows.append(row)
        publish()
        del incoming,original,packed,scales,weight,right_scale,tensors
        gc.collect();torch.cuda.empty_cache()
    assert rows and len(rows) == len(plan['captures'])
    publish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
