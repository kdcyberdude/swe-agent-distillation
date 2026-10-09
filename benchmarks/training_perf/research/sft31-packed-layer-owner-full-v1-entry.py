"""Conditional one-warmup/one-fixed-update 31B packed-owner entry; no live edits."""
import argparse
import ast
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PERF = HERE.parent
ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'
SFT = PERF / 'sft.py'
NATIVE_LOGICAL = ADAPTERS / 'qat_actor_native_marlin_linear_v4.py'


def load(name, path, logical=None):
    module = types.ModuleType(name)
    module.__file__ = str(logical or path)
    sys.modules[name] = module
    exec(compile(path.read_text(), str(path), 'exec'), module.__dict__)
    return module


def observer_tree(shim, original_source):
    tree = shim.initializer_tree(original_source)
    count = 0
    class Observe(ast.NodeTransformer):
        def visit_Assign(self, node):
            nonlocal count
            if ast.unparse(node) == 'value = value.to(dtype=torch.bfloat16)':
                count += 1
                return [node, ast.parse('_packed_reference_observe(source, value)').body[0]]
            return self.generic_visit(node)
    result = Observe().visit(copy.deepcopy(tree))
    assert count == 1
    return ast.fix_missing_locations(result)


def training_tree(source):
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    counts = {'begin': 0, 'end': 0}
    class Lifecycle(ast.NodeTransformer):
        def visit_Assign(self, node):
            if ast.unparse(node) == 'states = hidden(ids)':
                counts['begin'] += 1
                return [ast.parse('_packed_owner_begin()').body[0], node]
            return self.generic_visit(node)
        def visit_Expr(self, node):
            if ast.unparse(node) == 'loss.backward()':
                counts['end'] += 1
                return [node, ast.parse('_packed_owner_end()').body[0]]
            return self.generic_visit(node)
    result = ast.Module(body=[Lifecycle().visit(copy.deepcopy(function))], type_ignores=[])
    assert counts == {'begin': 1, 'end': 1}
    return ast.fix_missing_locations(result)


def main(args):
    plan = json.loads(args.plan.read_text())
    for path, expected in plan['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    identity = plan['checkpoint_identity']
    checkpoint = Path(identity['path'])
    stat = checkpoint.stat()
    assert [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == identity['stat']
    with checkpoint.open('rb') as stream:
        header = stream.read(int.from_bytes(stream.read(8), 'little'))
    assert hashlib.sha256(header).hexdigest() == identity['header_sha256']
    assert int(os.environ.get('WORLD_SIZE', 0)) == 6
    sys.path[:0] = [str(PERF), str(ADAPTERS), str(ROOT / 'benchmarks'), str(HERE)]
    assert 'qat_actor_native_marlin_linear_v4' not in sys.modules
    native = load('qat_actor_native_marlin_linear_v4', HERE / 'sft31-layer-backward-native-v1.draft.py', NATIVE_LOGICAL)
    original = importlib.import_module('qat_bf16_recomputed_policy_v1')
    factory25 = importlib.import_module('qat_bf16_recomputed_policy_v25')
    owner_module = load('packed_full_original_owner', HERE / 'sft31_layer_backward_owner_v1.draft.py')
    shim = load('packed_full_original_initializer_shim', HERE / 'sft31-packed-owner-full-loader-v1.py')
    isolated = shim.setup(original, factory25, owner_module.prepare_ignored_projection_shards)
    expected, observer = {}, {'CPU_source_hash_count': 0, 'CPU_source_hash_bytes': 0}
    layouts = plan['layouts']
    def observe(source, value):
        stem = source.removesuffix('.weight') if source else None
        if stem not in layouts:
            return
        import torch
        assert stem not in expected and value.device.type == 'cpu' and value.dtype == torch.bfloat16
        assert list(value.shape) == layouts[stem]['shape'] and value.is_contiguous()
        expected[stem] = hashlib.sha256(memoryview(value.view(torch.uint8).numpy()).cast('B')).hexdigest()
        observer['CPU_source_hash_count'] += 1
        observer['CPU_source_hash_bytes'] += value.numel() * value.element_size()
    namespace = {**isolated.init_policy.__globals__, '_packed_reference_observe': observe}
    exec(compile(observer_tree(shim, inspect.getsource(original.init_policy)), __file__, 'exec'), namespace)
    init_with_hashes = namespace['init_policy']
    transport = load('packed_full_transport_v1', HERE / 'sft31-packed-layer-owner-full-v1.py')
    holder = {}
    def init(policy, base):
        policy, mesh = init_with_hashes(policy, base)
        assert len(expected) == len(layouts) == 410
        owner = owner_module.LayerOwner(policy)
        import sft31_w4_input_vjp_v1 as decode
        begin, end, close, ledger = transport.install(owner, base / 'model.safetensors', layouts, expected, decode.decode_weight)
        native.set_native_layer_backward_owner(owner)
        holder.update(begin=begin, end=end, close=close, ledger=ledger, owner=owner)
        return policy, mesh
    selected = types.ModuleType('qat_bf16_recomputed_policy_v25')
    selected.__dict__.update(factory25.__dict__)
    selected.init_policy = init
    sys.modules['qat_bf16_recomputed_policy_v25'] = selected
    sys.argv = [str(SFT), *plan['sft_args'], '--output', str(args.output)]
    worker = importlib.import_module('sft')
    assert Path(worker.__file__).resolve() == SFT
    namespace = {**worker.main.__globals__, '_packed_owner_begin': lambda: holder['begin'](),
                 '_packed_owner_end': lambda: holder['end']()}
    exec(compile(training_tree(SFT.read_text()), __file__, 'exec'), namespace)
    namespace['main']()
    import torch.distributed as dist
    assert not dist.is_initialized()
    holder['close']()
    rank = int(os.environ['LOCAL_RANK'])
    if rank == 0:
        result_path = args.output / 'result.json'
        retained = result_path.read_text()
        with (args.output / 'result.sft-original.json').open('x') as stream:
            stream.write(retained)
        result = json.loads(retained)
        result['native_layer_backward_storage'] = {
            'mode': 'original_axis_packed_layer_owner', 'original_dense_shards_retained': True,
            'entry_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope': 'One reset shortSFT update; warmup-only represented-weight validation',
            'training_quality': 'unmeasured', 'measured_fullW_D2H_hashes': 0}
        result_path.write_text(json.dumps(result, indent=2) + '\n')
    with (args.output / f'packed-full-owner-rank{rank}.json').open('x') as stream:
        json.dump({'rank': rank, 'status': 'FULL60_SHORT_SCREEN_EXECUTED', 'observer': observer,
            'transport': holder['ledger'], 'CPU_reference_weight_sha256': expected,
            'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(),
            'source_sha256': plan['source_sha256'],
            'native_logical_file': str(NATIVE_LOGICAL),
            'native_executed_draft': str(HERE / 'sft31-layer-backward-native-v1.draft.py'),
            'entry_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'training_quality': 'unmeasured', 'whole_training_dram_gb_s': None}, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
