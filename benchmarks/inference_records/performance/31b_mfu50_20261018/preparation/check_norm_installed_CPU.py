"""CPU-only preflight of frozen native RMSNorm and actual checkpoint norm weights.

Synthetic semantic/interval cases only. The retained projection fixture is on
unavailable storage and is deliberately not substituted or claimed as checked.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from inference_31b_norm_determinism import (
    WEIGHTS, WIDTHS, native_function, numerical_report, reference_and_interval,
)

torch.set_num_threads(1)
assert torch.cuda.device_count() == 0
native = Path(importlib.util.find_spec('vllm').origin).parent / 'ir/ops/layernorm.py'
assert native.read_bytes() == Path('/preparation/native_IR_layernorm_v1.py').read_bytes()
operation = native_function(native.read_text())
rows, weights, ranges = [], {}, {}
with torch.inference_mode(), safe_open('/model/model.safetensors', framework='pt', device='cpu') as checkpoint:
    for width in WIDTHS:
        weight = checkpoint.get_tensor(WEIGHTS[width])
        assert weight.dtype == torch.bfloat16 and weight.shape == (width,)
        weights[str(width)] = dict(key=WEIGHTS[width], shape=list(weight.shape),
            sha256=hashlib.sha256(weight.view(torch.uint16).numpy().tobytes()).hexdigest())
        generator = torch.Generator().manual_seed(42 + width)
        stress = (torch.randn(2048, width, generator=generator) *
            torch.pow(2., torch.randint(-6, 7, (2048, 1), generator=generator))).to(torch.bfloat16)
        nonzero = stress[stress != 0].float().abs()
        ranges[str(width)] = dict(min_nonzero=float(nonzero.min()), maximum=float(nonzero.max()), finite=bool(torch.isfinite(stress).all()))
        assert ranges[str(width)]['finite'] and ranges[str(width)]['min_nonzero'] >= 2**-32 and ranges[str(width)]['maximum'] <= 2**32
        fixtures = dict(stress_first8=stress[:8], zero=torch.zeros(1, width, dtype=torch.bfloat16),
            epsilon_dominated=torch.full((1, width), 2**-20, dtype=torch.bfloat16),
            uniform_large=torch.full((1, width), 2**20, dtype=torch.bfloat16))
        spike = torch.zeros(1, width, dtype=torch.bfloat16); spike[0, 0] = 2**16
        fixtures['single_spike'] = spike
        for name, x in fixtures.items():
            for learned in (None, weight):
                ideal, low, high = reference_and_interval(x, learned, 1e-6)
                actual = operation(x, learned, 1e-6)
                report = numerical_report(actual, ideal, low, high)
                assert report['passed'], (width, name, learned is not None, report)
                sample = x[0].double().tolist()
                mean = math.fsum(v*v for v in sample) / width
                independent = []
                for column in (0, 1, width-1):
                    value = sample[column] / math.sqrt(mean + 1e-6)
                    if learned is not None: value *= float(learned[column])
                    error = abs(value - float(ideal[0, column]))
                    assert error <= 1e-12 * max(1., abs(value))
                    independent.append(error)
                corrupt = actual.clone()
                corrupt[0, 0] = float(high[0, 0]) + max(1., abs(float(high[0, 0])) + 1.)
                assert not numerical_report(corrupt, ideal, low, high)['passed']
                rows.append(dict(width=width, fixture=name, weighted=learned is not None,
                    interval_violations=report['interval_violations'], elements=actual.numel(),
                    max_absolute_FP64_error=report['max_absolute_FP64_error'],
                    RMS_FP64_error=report['RMS_FP64_error'], independent_scalar_errors=independent,
                    corrupted_output_rejected=True))
        del stress, nonzero, fixtures, spike
assert len(rows) == 30
print(json.dumps(dict(passed=True, CPU_only=True, torch_version=torch.__version__, GPU_devices=0,
    native_IR_sha256=hashlib.sha256(native.read_bytes()).hexdigest(), learned_weights=weights,
    GPU_stress_fixture_range_checks=ranges, cases=rows,
    retained_projection_fixture_checked=False, compiled_GPU_numerics_checked=False,
    model_quality_qualified=False, sustained_50pct_qualified=False,
    scope='Thirty synthetic CPU native-RMSNorm semantic/forward-interval cases with actual checkpoint weights, independent math.fsum scalar checks and deliberate corruption rejection. No torch.compile, model startup, GPU work, retained activation or performance qualification.')))
