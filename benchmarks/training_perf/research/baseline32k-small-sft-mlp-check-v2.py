"""Bounded operation check using original checkpoint weights, BF16 inputs and FP32 references."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    assert plan['admitted'] is True and not output.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == plan['gpu_uuid']
    for name, digest in plan['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s operation bound')))
    signal.alarm(120)
    began = time.monotonic()
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers.models.gemma4 import modeling_gemma4 as native
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == plan['gpu_uuid'].removeprefix('GPU-')
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    path = HERE / 'baseline32k-small-sft-mlp-chunks-v1.py'
    spec = importlib.util.spec_from_file_location('resident_mlp_chunks', path)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    chunked = candidate.create(torch, native.Gemma4TextMLP.forward, enabled=True)
    cases = []
    config = native.Gemma4TextConfig(**json.loads((ROOT / 'models/gemma-4-E2B-it/config.json').read_text())['text_config'])
    checkpoint = next((ROOT / 'models/gemma-4-E2B-it').glob('*.safetensors'))
    for layer in (0, 15):
        module = native.Gemma4TextMLP(config, layer).requires_grad_(False).to(device='cuda', dtype=torch.bfloat16)
        with safe_open(checkpoint, framework='pt', device='cpu') as file:
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                weight = file.get_tensor(f'model.language_model.layers.{layer}.mlp.{name}.weight')
                getattr(module, name).weight.data.copy_(weight)
        generator = torch.Generator(device='cuda').manual_seed(32768 + layer)
        x = torch.randn((1, 32768, 1536), device='cuda', dtype=torch.bfloat16, generator=generator).mul_(.03125).requires_grad_()
        dy = torch.randn(x.shape, device='cuda', dtype=torch.bfloat16, generator=generator).mul_(.03125)
        y = native.Gemma4TextMLP.forward(module, x)
        dx, = torch.autograd.grad(y, x, dy)
        control_y = y.detach()
        del y
        y = chunked(module, x)
        candidate_dx, = torch.autograd.grad(y, x, dy)
        totals = {key: 0. for key in ('ref_y2', 'ref_dx2', 'native_y_error2', 'native_dx_error2', 'candidate_y_error2', 'candidate_dx_error2')}
        outliers = {'forward': 0, 'input_VJP': 0}
        native_outliers = {'forward': 0, 'input_VJP': 0}
        comparative_error2 = {'forward': 0., 'input_VJP': 0.}
        changed_values = {'forward': 0, 'input_VJP': 0}
        maximum = {'forward': 0., 'input_VJP': 0.}
        weights = [getattr(module, name).weight.float() for name in ('gate_proj', 'up_proj', 'down_proj')]
        for start in range(0, 32768, 1024):
            sl = slice(start, start + 1024)
            ref_x = x[:, sl].detach().float().requires_grad_()
            ref_y = F.linear(F.gelu(F.linear(ref_x, weights[0]), approximate='tanh') * F.linear(ref_x, weights[1]), weights[2])
            ref_dx, = torch.autograd.grad(ref_y, ref_x, dy[:, sl].float())
            for key, reference, a, b in [('forward', ref_y.detach(), control_y[:, sl], y.detach()[:, sl]), ('input_VJP', ref_dx, dx[:, sl], candidate_dx[:, sl])]:
                assert all(bool(torch.isfinite(v).all()) for v in (reference, a, b))
                name = 'y' if key == 'forward' else 'dx'
                totals['ref_' + name + '2'] += float(reference.square().sum())
                totals['native_' + name + '_error2'] += float((a.float() - reference).square().sum())
                totals['candidate_' + name + '_error2'] += float((b.float() - reference).square().sum())
                # Declared before dispatch: relL2 <=1%; coordinate error <=3%|ref|+0.3% global RMS.
                rms = reference.square().mean().sqrt()
                ratio = (b.float() - reference).abs() / (.03 * reference.abs() + .003 * rms).clamp_min(1e-20)
                outliers[key] += int((ratio > 1).sum())
                native_ratio = (a.float() - reference).abs() / (.03 * reference.abs() + .003 * rms).clamp_min(1e-20)
                native_outliers[key] += int((native_ratio > 1).sum())
                comparative_error2[key] += float((a.float() - b.float()).square().sum())
                changed_values[key] += int((a.view(torch.uint16) != b.view(torch.uint16)).sum())
                maximum[key] = max(maximum[key], float(ratio.max()))
        errors = {side + '_' + name: (totals[side + '_' + name + '_error2'] / totals['ref_' + name + '2'])**.5 for side in ('native', 'candidate') for name in ('y', 'dx')}
        passed = all(v <= .01 for v in errors.values()) and all(n == 0 for n in outliers.values())
        comparative = {key: (comparative_error2[key] / totals['ref_' + name + '2'])**.5 for key, name in [('forward', 'y'), ('input_VJP', 'dx')]}
        comparative_passed = all(value <= 1e-4 for value in comparative.values())
        cases.append(dict(native_coordinate_outliers=native_outliers, candidate_vs_native_relative_L2=comparative, candidate_vs_native_changed_elements=changed_values, comparative_memory_screen_passed=comparative_passed, layer=layer, tokens=32768, intermediate_size=module.intermediate_size, relative_L2=errors, candidate_coordinate_outliers=outliers, maximum_bound_ratio=maximum, passed=passed))
        del module, x, dy, control_y, dx, y, candidate_dx, weights, ref_x, ref_y, ref_dx, reference, a, b, ratio
        torch.cuda.empty_cache()
    output.mkdir()
    (output / 'result.json').write_text(json.dumps(dict(passed=all(c['comparative_memory_screen_passed'] for c in cases), absolute_FP32_numerical_qualified=all(c['passed'] for c in cases), cases=cases, seconds=time.monotonic()-began, source_sha256=plan['source_sha256'], actual_checkpoint_weights=True, inputs='Synthetic represented BF16 inputs/incoming gradients; absolute FP32 reference uses exactly these inputs', tolerance=plan['tolerance'], training_quality_qualified=False, complete_cycle_qualified=False), indent=2)+'\n')
    assert all(c['comparative_memory_screen_passed'] for c in cases), cases


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true')
    p.add_argument('--plan', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.run:
        run(a.plan, a.output)
    else:
        print('{"default_off":true,"GPU_calls":0}')
