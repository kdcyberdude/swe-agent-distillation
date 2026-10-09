"""Held single-head boundary capture; original selected_logprobs remains unchanged."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo31-TRAIN-local-head-boundary-resume-20261008'
PREPARATION = HERE / (PREFIX + '-preparation-v2.json')
ACTUAL_PLAN = HERE / (PREFIX + '-admitted-plan-v2.json')
ORIGINAL = HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-worker-v1.py'
ORIGINAL_SHA = '3267890c8ad1a8eafbffa3b925142e5874649208cffa0dd8e8f03cb7fa1c2563'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def pinned(link):
    require(sha(link['path']) == link['sha256'], 'Actual retained source changed: ' + link['path'])
    return Path(link['path'])


def operands(spec):
    capture = read(pinned(spec['actual_capture']))
    require(capture['status'] == 'ACTUAL_NATIVE_HEAD_OPERANDS_CAPTURED'
            and capture['stochastic_rollouts'] == capture['optimizer_steps'] == 0
            and [row['action_index'] for row in capture['rows']] == spec['target_action_indices'] == [0, 109],
            'Original actual prescribed native capture required')
    reference = read(pinned(spec['actual_conditional_reference']))
    require(reference['status'] == 'ACTUAL_CONDITIONAL_HEAD_DIAGNOSTICS_REPORTED'
            and reference['actual_capture'] == spec['actual_capture']
            and reference['retained_vectors'] == spec['actual_reference_vectors'], 'Same actual retained reference vectors')
    pinned(spec['actual_reference_vectors'])
    head = capture['rows'][0]['effective_head']
    require(head['dtype'] == 'BF16' and head['shape'] == [262144, 5376]
            and pinned(head).stat().st_size == 2818572288, 'Exact actual represented head')
    for row in capture['rows']:
        require(row['effective_head'] == head and row['actual_committed_token_verified'] is True
                and row['local_VJP']['incoming_selected_logprob_gradient'] == 1.0, 'Common actual head/unit derivative')
        pinned(row['tensor'])
        pinned(row['local_VJP'])
    return capture['rows']


def inventory(sources):
    result = []
    for name, module in sorted(sys.modules.copy().items()):
        value = vars(module).get('__file__') if module is not None else None
        if not value:
            continue
        require(isinstance(value, str) and Path(value).is_absolute(), 'Actual import file must be absolute: ' + name)
        path = Path(value).resolve()
        if not path.is_relative_to(ROOT) or path.is_relative_to(ROOT / 'benchmarks/.venv'):
            continue
        require(path.is_file(), 'Owned repository import file missing: ' + name)
        require(sources.get(str(path)) == sha(path), 'Unpinned repository import: ' + name)
        result.append({'module': name, 'path': str(path), 'sha256': sources[str(path)]})
    require(not any(name.split('.')[0] in ('vllm', 'transformers', 'requests', 'httpx') for name in sys.modules),
            'Single-head operation must import no model engine or HTTP client')
    return result


def admission(path, output):
    require(os.environ.get('GRPO31_NATIVE_HEAD_CAPTURE_ARMED') != '1'
            and sha(ORIGINAL) == ORIGINAL_SHA, 'Unarmed exact original queue admission source')
    module_spec = importlib.util.spec_from_file_location('_grpo31_original_native_head_admission', ORIGINAL)
    original = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = original
    module_spec.loader.exec_module(original)
    namespace = dict(original.admission.__globals__, PREPARATION=PREPARATION, ACTUAL_PLAN=ACTUAL_PLAN,
                     selected_case=operands)
    function = FunctionType(original.admission.__code__, namespace, original.admission.__name__,
                            original.admission.__defaults__, original.admission.__closure__)
    function.__kwdefaults__ = original.admission.__kwdefaults__
    spec, lease = function(path, output)
    require(spec['optimizer_admission'] is False and spec['budgets']['worker_seconds'] == 120
            and spec['budgets']['queue_seconds'] == 150 and spec['incoming_selected_logprob_gradient'] == 1.0,
            'Protected bounded local-head diagnostic only')
    inventory(spec['source_sha256'])
    return spec, lease


def run(path, output):
    began = time.monotonic()
    spec, lease = admission(path, output)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Single-head GPU120s')))
    signal.alarm(120)
    output.mkdir(parents=True, exist_ok=False)
    import torch
    from torch.overrides import TorchFunctionMode
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    from resum_training import selected_logprobs
    require(selected_logprobs.__module__ == 'resum_training' and torch.cuda.device_count() == 1,
            'Original selected objective and one leased CUDA device')
    device = str(torch.cuda.get_device_properties(0).uuid)
    if not device.startswith('GPU-'):
        device = 'GPU-' + device
    require(device == spec['gpu_uuid'], 'Exact physical GPU1 UUID')
    inventory(spec['source_sha256'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision('highest')
    rows = operands(spec)
    identity = rows[0]['effective_head']
    weight = torch.from_file(identity['path'], shared=False, size=262144 * 5376,
                             dtype=torch.bfloat16).reshape(262144, 5376).to('cuda')
    reports = []
    for variant in ('original_BF16_control', 'FP32_head_TF32_off_BF16_input_gradient'):
        if variant != 'original_BF16_control':
            weight = weight.float()
            torch.cuda.empty_cache()
        for row in rows:
            data = load_file(row['tensor']['path'], device='cuda')
            h = data['hidden_BF16'].detach().clone().requires_grad_(True)
            ids = torch.tensor([0, row['selected_token_id']], dtype=torch.long, device='cuda')
            positions = torch.tensor([1], dtype=torch.long, device='cuda')
            raw_outputs = []
            before_cast = []
            after_cast = []

            def head(states):
                value = torch.nn.functional.linear(states if variant == 'original_BF16_control' else states.float(), weight)
                raw_outputs.append(value)
                value.register_hook(lambda gradient, value=value:
                    after_cast.append((value.detach().cpu(), gradient.detach().cpu())))
                return value

            class FloatCotangentTap(TorchFunctionMode):
                def __torch_function__(self, function, types, args=(), kwargs=None):
                    value = function(*args, **(kwargs or {}))
                    if (getattr(function, '__name__', '') == 'float' and args
                            and any(args[0] is raw for raw in raw_outputs)):
                        raw = args[0]
                        value.register_hook(lambda gradient, raw=raw:
                            before_cast.append((raw.detach().cpu(), gradient.detach().cpu())))
                    return value

            # Every intercepted function delegates once. Hooks return None and
            # only copy gradients; the original selected_logprobs body is used.
            with FloatCotangentTap():
                score = selected_logprobs(h, head, ids, positions, chunk_size=1, softcap=30.0)
                grad, = torch.autograd.grad(score, h, torch.ones_like(score))
            require(len(before_cast) == len(after_cast) == 1, 'Exactly one actual head boundary cotangent per original backward')
            require(torch.equal(before_cast[0][0], after_cast[0][0]), 'Same actual pre-logits for the paired cotangents')
            values = {'hidden_BF16': h.detach().cpu(), 'local_pre_logits': after_cast[0][0],
                      'gZ_before_float_backward_cast_FP32': before_cast[0][1],
                      'gZ_after_float_backward_cast': after_cast[0][1],
                      'gH_BF16': grad.detach().cpu(), 'selected_logprob_FP32': score.detach().cpu()}
            require(all(bool(torch.isfinite(value).all()) for value in values.values())
                    and values['gH_BF16'].dtype == torch.bfloat16
                    and values['gZ_before_float_backward_cast_FP32'].dtype == torch.float32,
                    'Finite actual boundary tensors and preserved BF16 input gradient')
            expected = values['gZ_before_float_backward_cast_FP32'].to(values['gZ_after_float_backward_cast'].dtype)
            cast_verified = bool(torch.equal(expected, values['gZ_after_float_backward_cast']))
            require(cast_verified, 'Actual cotangent cast must match the original graph')
            target = output / ('action-%03d-%s.safetensors' % (row['action_index'], variant))
            save_file(values, str(target))
            original = load_file(row['local_VJP']['path'])
            repeatability = float((values['gH_BF16'].float() - original['gH_BF16'].float()).abs().max().item())
            reports.append({'action_index': row['action_index'], 'selected_token_id': row['selected_token_id'],
                'variant': variant, 'payload': {'path': str(target), 'sha256': sha(target)},
                'local_pre_dtype': str(values['local_pre_logits'].dtype),
                'gZ_before_cast_dtype': str(values['gZ_before_float_backward_cast_FP32'].dtype),
                'gZ_after_cast_dtype': str(values['gZ_after_float_backward_cast'].dtype),
                'actual_cotangent_cast_verified': cast_verified, 'actual_head_call_count': len(raw_outputs),
                'gradient_BF16_final': True, 'original_gH_repeatability_max_abs_diagnostic': repeatability})
            del raw_outputs, before_cast, after_cast, values, original, data, h, score, grad
    report = {'schema': 'grpo31_actual_local_head_boundary_capture_v1', 'status': 'ACTUAL_LOCAL_HEAD_BOUNDARIES_CAPTURED',
        'queue_lease': lease, 'actual_native_capture': spec['actual_capture'],
        'actual_reference_vectors': spec['actual_reference_vectors'], 'rows': reports,
        'original_selected_logprobs_source_unchanged': True, 'incoming_selected_logprob_gradient': 1.0,
        'FP32_head_TF32_allowed': False, 'BF16_reduced_precision_reduction_allowed': False,
        'torch_version': torch.__version__, 'local_import_inventory': inventory(spec['source_sha256']),
        'GPU_peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'wall_seconds': time.monotonic() - began,
        'LLM_engine_loads': 0, 'HTTP_requests': 0, 'new_rollouts': 0, 'optimizer_steps': 0,
        'full_policy_native_derivative_qualified': False, '32768_backward_fit_qualified': False,
        'quality_qualified': False, 'automatic_qualification': False}
    with (output / 'result.json').open('x') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0,"payload_reads":0}')
        return
    require(args.plan is not None and args.output is not None, 'Exact root-admitted plan/output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
