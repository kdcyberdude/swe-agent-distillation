"""Same-representation dense/Marlin screen; queue admission supplies one GPU.

QKV uses retained real projection inputs. MLP/down/o cases use seeded synthetic
inputs and establish operation speed only. No model update or MFU claim.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

try:
    from . import large_sft_run as base
except ImportError:
    import large_sft_run as base

POLICY = dict(relative_L2_max=.005, representation_excess_over_RMS_max=.02,
              significant_outlier_count=0)


def timed(torch, operation):
    operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(8):
            result = operation()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop)/8000)
        del result
    return dict(seconds=samples, median_seconds=statistics.median(samples))


def run(plan, output):
    assert plan['policy'] == POLICY and plan['seed'] == 7
    assert os.environ['CUDA_VISIBLE_DEVICES'] == plan['uuid']
    for path, digest in plan['source_sha256'].items():
        assert base.sha(path) == digest, path
    sys.path[:0] = [str(base.ROOT/'grpo_workstation_lab/adapters'), str(base.HERE)]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import qat_actor_native_marlin_linear_v4 as native
    import large_sft_rmsnorm_oracle as metrics
    decode = base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py', 'dense_probe_decode')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid).lower().removeprefix('gpu-') == plan['uuid'].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/properties.total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    native.disable_native_marlin_cpu_mirror()
    torch.manual_seed(7)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in plan['cases']:
        layer, kind = case['layer'], case['kind']
        prefix = f'model.language_model.layers.{layer}.'
        if kind == 'qkv':
            stems = tuple(prefix+'self_attn.'+s for s in (
                'q_proj', 'k_proj', 'v_proj' if layer % 6 != 5 else 'k_proj'))
            capture = case['capture']
            assert base.sha(capture['path']) == capture['sha256']
            inputs = load_file(capture['path'])['inputs'][:, :1024].cuda().contiguous()
            actual = True
        else:
            stems = tuple(prefix+s for s in {
                'gate_up':('mlp.gate_proj','mlp.up_proj'),
                'down':('mlp.down_proj',), 'o':('self_attn.o_proj',)}[kind])
            width = 21504 if kind == 'down' else (16384 if kind == 'o' and layer % 6 == 5 else 8192 if kind == 'o' else 5376)
            inputs = torch.randn(1,1024,width,device='cuda',dtype=torch.bfloat16)
            actual = False
        with safe_open(str(native.BASE/'model.safetensors'), framework='pt', device='cpu') as reader:
            packed = torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in stems]).cuda()
            scales = torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in stems]).cuda()
        weight = decode.decode_weight(packed, scales)
        n, k = weight.shape
        descriptor = native.make_native_marlin_spec(native.BASE, stems[0], (n,k))
        descriptor.update(group_stems=stems, group_shape=(n,k), output_slice=(0,n))
        native_output = native._native_forward(inputs, descriptor)
        candidate = torch.nn.functional.linear(inputs, weight)
        selected = [0,1,127,128,511,1023]
        reference = inputs[:,selected].double() @ weight.double().T
        checks = dict(native_FP64=metrics.metric(torch,native_output[:,selected],reference),
                      candidate_FP64=metrics.metric(torch,candidate[:,selected],reference),
                      candidate_native=metrics.metric(torch,candidate,native_output.double()))
        passed = all(checks[key]['finite'] and checks[key]['relative_L2'] <= .005
            and checks[key]['max_representation_excess_over_RMS'] <= .02
            and checks[key]['significant_outlier_count'] == 0 for key in ('native_FP64','candidate_FP64'))
        incoming = torch.randn_like(candidate)
        x = inputs.detach().requires_grad_()
        value = torch.nn.functional.linear(x,weight)
        derivative, = torch.autograd.grad(value,x,incoming)
        gradient_reference = incoming[:,selected].double() @ weight.double()
        gradient_check = metrics.metric(torch,derivative[:,selected],gradient_reference)
        passed &= gradient_check['finite'] and gradient_check['relative_L2'] <= .005
        del reference, gradient_reference, candidate, native_output, value, x, derivative, incoming
        timings = dict(marlin=timed(torch,lambda:native._native_forward(inputs,descriptor)),
            dense_cached=timed(torch,lambda:torch.nn.functional.linear(inputs,weight)),
            dense_decode_each=timed(torch,lambda:torch.nn.functional.linear(inputs,decode.decode_weight(packed,scales))))
        rows.append(dict(layer=layer,kind=kind,actual_model_projection_inputs=actual,
            shape=[1024,n,k], comparisons=checks,gradient_FP64=gradient_check,passed=bool(passed),
            timing=timings,cached_speedup=timings['marlin']['median_seconds']/timings['dense_cached']['median_seconds']))
        base.write(output/'result.json',dict(cases=rows,policy=POLICY,
            passed=all(r['passed'] for r in rows),MFU_qualification=False,
            training_quality_qualified=False,source_sha256=plan['source_sha256'],
            scope=__doc__,peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        del inputs, packed, scales, weight
        native.clear_native_marlin_gpu_cache()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = base.read(args.plan)
    if 'members' in plan:
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
        for path, digest in plan['source_sha256'].items():
            assert base.sha(path) == digest, path
        args.output.mkdir(parents=True, exist_ok=False)
        for member in plan['members']:
            selected = base.read(member)
            assert selected['gpu'] in (2,5) and selected['uuid'] == plan['GPU_UUIDs'][selected['gpu']]
            command = [sys.executable,__file__,'--plan',member,'--output',str(args.output/f"gpu{selected['gpu']}")]
            subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':selected['uuid']},
                           timeout=140,check=True)
    else:
        run(plan,args.output)
