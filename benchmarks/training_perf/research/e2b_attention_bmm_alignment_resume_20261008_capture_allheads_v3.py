"""Prospective actual AV/dQ capture: rank1 all heads or rank5 geometry head0."""
import ast
import hashlib
import json
from pathlib import Path
import sys

import e2b_attention_bmm_alignment_resume_20261008_capture as original

HERE, ROOT, UUID = original.HERE, original.ROOT, original.UUID
PREPARATIONS = {
    1: HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-allheads-preparation-v3.json',
    5: HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-geometry-rank5-preparation-v3.json',
}
CASES = {1: (7437, list(range(8))), 5: (8126, [0])}


def guard_owned_modules(plan):
    prefixes = [ROOT / relative for relative in ('benchmarks/training_perf', 'benchmarks/gpu_setup', 'grpo_workstation_lab')]
    inventory = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        # Torch installs these two pseudo modules with deliberately relative file names.
        if (name, filename) in (('torch.classes', '_classes.py'), ('torch.ops', '_ops.py')):
            continue
        path = Path(filename).resolve()
        if any(path.is_relative_to(prefix) for prefix in prefixes):
            digest = original.sha(path)
            original.require(plan['source_sha256'].get(str(path)) == digest, 'Actual owned imported source pin: ' + name)
            inventory[name] = dict(path=str(path), sha256=digest)
    return inventory


def native_meta(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype),
                device=str(tensor.device), storage_offset=tensor.storage_offset())


def signature(tensor):
    return (tensor.data_ptr(), tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))


def save_actual(state, torch, output, gate, name, tensors, extra, heads, archive_cap):
    from safetensors.torch import save_file
    metadata = {key: native_meta(value) for key, value in tensors.items()}
    retained = name in ('forward-AV', 'backward-QK-1', 'incoming-AV')
    if name == 'incoming-QK':
        state['QK_incoming_signature'] = signature(tensors['gY'])
    if name == 'backward-QK-1':
        original.require(signature(tensors['A']) == state['QK_incoming_signature'], 'Native dQ A must be the same incoming QK gradient view')
        state['incoming_QK_alias_verified'] = True
    if not retained:
        return dict(name=name, retained_payload=False, tensors=metadata, **extra)
    values = {}
    for key, tensor in tensors.items():
        original.require(tensor.ndim == 3 and tensor.shape[0] == 8 and tensor.dtype == torch.bfloat16 and tensor.is_cuda,
                         'Actual original eight-head BF16 tensors')
        broadcast = heads == list(range(8)) and tensor.stride(0) == 0
        value = (tensor if heads == list(range(8)) and not broadcast else tensor[0]).detach().contiguous().cpu()
        original.require(bool(torch.isfinite(value).all()), 'Every retained actual represented value must be finite')
        state['archive_bytes'] += value.numel() * value.element_size()
        original.require(state['archive_bytes'] <= archive_cap - 2**20, 'Prospective actual payload archive bound')
        values[key] = value
        buffer = memoryview(value.view(torch.uint8).numpy()).cast('B')
        metadata[key].update(represented_heads=heads, represented_shape=list(value.shape), finite_checked=True,
            representation='native_zero_head_stride' if broadcast else ('all_actual_heads' if len(heads) == 8 else 'actual_head0'),
            payload_sha256=hashlib.sha256(buffer).hexdigest())
    path = output / (name + '.safetensors')
    save_file(values, str(path))
    original.require(sum(p.stat().st_size for p in output.glob('*.safetensors')) <= archive_cap, 'Actual complete archive cap')
    gate()
    return dict(name=name, retained_payload=True, proof=dict(path=str(path), sha256=original.sha(path)), tensors=metadata, **extra)


def fork_sft(source, rank):
    original.require(rank in CASES, 'Exactly the two prospective actual cases')
    for before, old_after in original.SFT_PATCHES:
        after = old_after.replace('_original_global_batch["examples"][1]', '_original_global_batch["examples"][' + str(rank) + ']')
        original.require(source.count(before) == 1 and after not in source, 'Exact original local-capture SFT seam')
        source = source.replace(before, after, 1)
    return source


def inverse_sft(source, rank):
    for before, old_after in reversed(original.SFT_PATCHES):
        after = old_after.replace('_original_global_batch["examples"][1]', '_original_global_batch["examples"][' + str(rank) + ']')
        original.require(source.count(after) == 1, 'Exact prospective local-capture inverse')
        source = source.replace(after, before, 1)
    return source


def source(name):
    raw = Path(original.__file__).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == name)
    code = ast.get_source_segment(raw, node)
    if name == 'install_capture':
        begin, end = code.index('    def save(name, tensors, extra):'), code.index('    class Observe(')
        code = code[:begin] + '    def save(name, tensors, extra):\n        return save_actual(state, torch, output, gate, name, tensors, extra, HEADS, ARCHIVE_CAP)\n\n' + code[end:]
        before = 'query.shape == (1, 8, 7437, 512)'
        original.require(code.count(before) == 1, 'Actual first-global query guard')
        return code.replace(before, 'query.shape == (1, 8, SOURCE_N, 512)', 1)
    original.require(name == 'run', 'Only original capture envelope and observer are forked')
    patches = [
        ('input_tokens=7437,', 'input_tokens=SOURCE_N,'),
        ('    completed, stopped, error, local, cache_metadata = False, False, None, None, None\n',
         '    completed, stopped, error, local, cache_metadata = False, False, None, None, None\n    owned_before = None\n'),
        ('        def arithmetic_enter(module):\n',
         '        def arithmetic_enter(module):\n            nonlocal owned_before\n            require(owned_before is None, "Exactly one actual local arithmetic scope")\n            owned_before = guard_owned_modules(plan)\n            write(output / "owned-module-inventory-before-arithmetic.json", owned_before)\n'),
        ("schema='e2b_attention_bmm_actual_rank1_capture_v1'", "schema='e2b_attention_bmm_actual_head_capture_v3'"),
        ('            archive_bytes=sum(p.stat().st_size for p in output.glob(\'*.safetensors\')),\n',
         '            archive_bytes=sum(p.stat().st_size for p in output.glob(\'*.safetensors\')),\n'
         '            actual_fixture_rank=SOURCE_RANK, represented_heads=HEADS,\n'
         '            owned_modules_before_arithmetic=owned_before, owned_modules_at_exit=guard_owned_modules(plan),\n'
         '            incoming_QK_alias_verified=capture.get("incoming_QK_alias_verified", False) if capture else False,\n'),
    ]
    for before, after in patches:
        original.require(code.count(before) == 1, 'Exact original capture scope seam changed')
        code = code.replace(before, after, 1)
    return code


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    rank = plan['scope']['actual_fixture_rank']
    original.require(rank in CASES, 'Actual declared fixture rank')
    n, heads = CASES[rank]
    original.require(plan['scope']['represented_heads'] == heads and plan['scope']['input_tokens'] == n,
                     'Exactly the protected actual geometry/head scope')
    namespace = {**vars(original), '__file__': str(Path(__file__).resolve()), 'PREP': PREPARATIONS[rank],
                 'HEADS': heads, 'SOURCE_N': n, 'SOURCE_RANK': rank, 'ARCHIVE_CAP': plan['archive_max_bytes'],
                 'save_actual': save_actual, 'fork_sft': lambda text: fork_sft(text, rank),
                 'guard_owned_modules': guard_owned_modules}
    exec(compile(source('install_capture'), __file__ + ':same-native-observer-selected-payloads', 'exec'), namespace)
    exec(compile(source('run'), __file__ + ':same-native-local-capture-owned-closure', 'exec'), namespace)
    return namespace['run'](plan_path, output)


if __name__ == '__main__':
    parser = original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output, 'Exact root plan and fresh output required')
        run(args.plan, args.output)
