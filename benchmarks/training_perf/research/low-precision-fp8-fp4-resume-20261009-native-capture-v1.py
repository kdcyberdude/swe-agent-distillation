"""Held passive current E2B wide down-projection operands and input VJP.

Reuse the admitted single-card original local backward envelope, stop before
the optimizer and retain native BF16 values. No low-precision kernel runs here.
"""
import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys

import e2b_attention_bmm_alignment_resume_20261008_capture as envelope

HERE = Path(__file__).resolve().parent
PREP = HERE / 'low-precision-fp8-fp4-resume-20261009-capture-preparation-v1.json'
TARGET = {}


def select_target(text):
    envelope.require(not TARGET, 'Exactly one current original text-model setup')
    mlp = text.layers[15].mlp
    envelope.require(mlp.hidden_size == 1536 and mlp.intermediate_size == 12288,
                     'Actual original layer15 wide MLP geometry')
    TARGET['module'] = mlp.down_proj


def owned_modules(plan):
    prefixes = [envelope.ROOT / part for part in
                ('benchmarks/training_perf', 'benchmarks/gpu_setup', 'grpo_workstation_lab')]
    inventory = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if not filename or (name, filename) in (('torch.classes', '_classes.py'), ('torch.ops', '_ops.py')):
            continue
        path = Path(filename).resolve()
        if any(path.is_relative_to(prefix) for prefix in prefixes):
            digest = envelope.sha(path)
            envelope.require(plan['source_sha256'].get(str(path)) == digest,
                             'Actual owned imported source omitted or changed: ' + name)
            inventory[name] = dict(path=str(path), sha256=digest)
    return inventory


def install_capture(torch, output, gate):
    from safetensors.torch import save_file
    module = TARGET['module']
    envelope.require(type(module) is torch.nn.Linear and module.bias is None
                     and module.in_features == 12288 and module.out_features == 1536
                     and not module.weight.requires_grad,
                     'Frozen native bias-free down projection required')
    shapes = dict(X=(1, 7437, 12288), W=(1536, 12288), Y=(1, 7437, 1536),
                  gY=(1, 7437, 1536), gX=(1, 7437, 12288))
    values, metadata, handles = {}, {}, []
    state = dict(armed=False, rows=[], incoming=[], counts={}, entry=None, backward=None)
    original_forward = module.forward

    def retain(name, value):
        envelope.require(name not in values and tuple(value.shape) == shapes[name]
                         and value.dtype == torch.bfloat16 and value.is_cuda,
                         'Unique actual BF16 represented tensor: ' + name)
        saved = value.detach().to(device='cpu', copy=True).contiguous()
        envelope.require(bool(torch.isfinite(saved).all()), 'Actual finite native operand: ' + name)
        payload = memoryview(saved.view(torch.uint8).numpy()).cast('B')
        metadata[name] = dict(shape=list(value.shape), stride=list(value.stride()),
            dtype=str(value.dtype), device=str(value.device), storage_offset=value.storage_offset(),
            requires_grad=value.requires_grad, payload_sha256=hashlib.sha256(payload).hexdigest(),
            represented_shape=list(saved.shape), finite=True)
        values[name] = saved
        gate()

    def gradient(name):
        def observed(value):
            state['counts'][name] = state['counts'].get(name, 0) + 1
            envelope.require(state['counts'][name] == 1, 'One native tensor-gradient observation: ' + name)
            retain(name, value)
            # Returning None preserves the actual original gradient object.
        return observed

    def before(actual_module, args):
        envelope.require(actual_module is module and len(args) == 1, 'Original down input signature')
        state['counts']['forward_observations'] = state['counts'].get('forward_observations', 0) + 1
        if 'X' in values:
            return
        x = args[0]
        envelope.require(x.requires_grad and x.grad_fn is not None and x.grad_fn.name() == 'MulBackward0',
                         'Original GELU/up product must feed down GEMM')
        retain('X', x)
        retain('W', module.weight)
        handles.append(x.register_hook(gradient('gX')))

    def after(actual_module, args, result):
        if 'Y' in values:
            return
        envelope.require(actual_module is module and result.requires_grad, 'Native differentiable down output')
        node = result.grad_fn
        envelope.require(node is not None and node.name() == 'UnsafeViewBackward0'
                         and len(node.next_functions) == 1, 'Original native linear output view')
        mm = node.next_functions[0][0]
        envelope.require(mm is not None and mm.name() == 'MmBackward0', 'Original native down matrix multiply')
        saved_w = mm._saved_mat2
        expected_w = module.weight.t()
        envelope.require(saved_w.data_ptr() == expected_w.data_ptr()
                         and saved_w.storage_offset() == expected_w.storage_offset()
                         and tuple(saved_w.shape) == tuple(expected_w.shape)
                         and tuple(saved_w.stride()) == tuple(expected_w.stride()),
                         'Native saved matrix must alias the original frozen transposed weight')
        retain('Y', result)
        handles.append(result.register_hook(gradient('gY')))
        state['armed'] = True
        state['entry'] = dict(module='text_model.layers.15.mlp.down_proj', original_operator='aten.mm',
            forward='Y=BF16(X @ W.T)', input_VJP='gX=BF16(gY @ W)',
            incoming='Actual complete original local scaled masked SFT loss',
            incoming_replaced=False, frozen_weight_gradient=False, original_weight_alias_verified=True,
            original_forward_method_changed=False)

    handles.extend((module.register_forward_pre_hook(before), module.register_forward_hook(after)))

    def complete():
        envelope.require(set(values) == set(shapes) and state['counts'].get('gY') == state['counts'].get('gX') == 1,
                         'All native forward operands/results and input VJP required')
        path = output / 'native-wide-down.safetensors'
        save_file(values, str(path))
        envelope.require(path.stat().st_size <= 2**30, 'One-GiB native operand archive cap')
        state['rows'] = [dict(name='native-wide-down', proof=dict(path=str(path), sha256=envelope.sha(path)),
                              tensors=metadata, original_result_returned=True)]
        state['incoming'] = [dict(name='gY', payload_sha256=metadata['gY']['payload_sha256'],
                                 provenance='Actual original tensor hook, before native MmBackward0')]
        gate()

    state['complete'] = complete

    def restore():
        for handle in handles:
            handle.remove()
        handles.clear()
        envelope.require(module.forward == original_forward, 'Original down forward method preserved')
        TARGET.clear()
        return True

    return nullcontext(), state, restore


PATCHES = (
    ("        require(initial == plan['initial_adapter_sha256'], 'Original rank1 initial adapters required')\n",
     "        require(initial == plan['initial_adapter_sha256'], 'Original rank1 initial adapters required')\n"
     "        require(loss == plan['expected_local_loss'], 'Retained current local warmup loss must match')\n"),
    ('        nonlocal cache_metadata\n',
     '        nonlocal cache_metadata\n        select_target(text)\n'),
    ("        require(capture and capture['armed'] and dict(capture['counts']) ==\n"
     "                {'forward': 2, 'backward-AV': 2, 'backward-QK': 2}, 'Complete actual six BMM contractions')\n"
     "        require(len(capture['rows']) == 6 and len(capture['incoming']) == 2 and capture['backward'] is None,\n"
     "                'Complete local forward and backward operand archive')\n",
     "        require(capture and capture['armed'], 'Actual native wide down projection observed')\n"
     "        capture['complete']()\n"),
    ("schema='e2b_attention_bmm_actual_rank1_capture_v1'", "schema='low_precision_native_wide_down_capture_v1'"),
    ("            attention_entry=capture.get('entry') if capture else None,\n",
     "            linear_entry=capture.get('entry') if capture else None,\n"),
    ('        def arithmetic_enter(module):\n',
     '        def arithmetic_enter(module):\n'
     '            write(output / "owned-module-inventory-before-arithmetic.json", owned_modules(plan))\n'),
    ('            archive_bytes=sum(p.stat().st_size for p in output.glob(\'*.safetensors\')),\n',
     '            archive_bytes=sum(p.stat().st_size for p in output.glob(\'*.safetensors\')),\n'
     '            owned_modules_at_exit=owned_modules(plan),\n'
     '            new_FP64_operations=0, new_FP32_reference_operations=0, low_precision_kernel_calls=0,\n'),
)


def original_run_source():
    text = Path(envelope.__file__).read_text()
    node = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    return ast.get_source_segment(text, node)


def fork_run_source():
    text = original_run_source()
    for before, after in PATCHES:
        envelope.require(text.count(before) == 1 and after not in text, 'Exact passive capture-envelope seam')
        text = text.replace(before, after, 1)
    return text


def inverse_run_source(text):
    for before, after in reversed(PATCHES):
        envelope.require(text.count(after) == 1, 'Exact capture-envelope inverse seam')
        text = text.replace(after, before, 1)
    return text


def run(plan, output):
    namespace = {**vars(envelope), '__file__': str(Path(__file__).resolve()), 'PREP': PREP,
                 'install_capture': install_capture, 'select_target': select_target, 'owned_modules': owned_modules}
    exec(compile(fork_run_source(), __file__ + ':passive-native-wide-down', 'exec'), namespace)
    return namespace['run'](plan, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"new_FP64_operations":0}')
        return
    envelope.require(args.plan and args.output, 'Root admission and fresh output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
