"""No model/GPU load: exact header geometry and two isolated readonly AST seams."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main(output):
    began = time.monotonic()
    assert os.sched_getaffinity(0) == {34, 35}
    plan_path = HERE / 'sft31-packed-layer-owner-full-v1-plan.json'
    plan = json.loads(plan_path.read_text())
    for path, expected in plan['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    shim = load('full_loader_cpu_ast_only', HERE / 'sft31-packed-owner-full-loader-v1.py')
    entry = load('full_owner_entry_cpu_ast_only', HERE / 'sft31-packed-layer-owner-full-v1-entry.py')
    owner = load('full_owner_transport_cpu_ast_only', HERE / 'sft31-packed-layer-owner-full-v1.py')
    helpers = owner.helpers()
    checkpoint = Path(plan['checkpoint_identity']['path'])
    stat = checkpoint.stat()
    assert [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == plan['checkpoint_identity']['stat']
    with checkpoint.open('rb') as stream:
        raw = stream.read(int.from_bytes(stream.read(8), 'little'))
    assert hashlib.sha256(raw).hexdigest() == plan['checkpoint_identity']['header_sha256']
    header = json.loads(raw)
    selected = {key.removesuffix('.weight_packed') for key in header if key.startswith('model.language_model.layers.') and key.endswith('.weight_packed')}
    assert selected == set(plan['layouts']) and len(selected) == 410
    layers, dense_local = [], [0] * 6
    for layer in range(60):
        actual = [(stem, row) for stem, row in plan['layouts'].items() if row['layer'] == layer]
        assert len(actual) in (6, 7)
        entries = [(stem, SimpleNamespace(weight=SimpleNamespace(shape=row['shape'])), 0) for stem, row in actual]
        descriptors, local = helpers.packed_descriptors(entries)
        for descriptor in descriptors:
            stem, n, k = descriptor['stem'], descriptor['n'], descriptor['k']
            assert header[stem + '.weight_packed']['shape'] == [n, k // 8] and header[stem + '.weight_packed']['dtype'] == 'I32'
            assert header[stem + '.weight_scale']['shape'] == [n, k // 32] and header[stem + '.weight_scale']['dtype'] == 'BF16'
            assert descriptor['offset'] % 4 == descriptor['q_bytes'] % 4 == descriptor['s_bytes'] % 4 == 0
            for rank in range(6):
                rows = min(math.ceil(n / 6), max(0, n - rank * math.ceil(n / 6)))
                dense_local[rank] += rows * k * 2
        layers.append({'layer': layer, 'projections': len(actual), 'resident_local_packed_bytes': local,
            'logical_gather_output_bytes': 6 * local, 'retained_dense_bytes': sum(row['shape'][0] * row['shape'][1] * 2 for _, row in actual)})
    assert sum(layer['resident_local_packed_bytes'] for layer in layers) == owner.RESIDENT_BYTES == 2745862560
    assert max(layer['retained_dense_bytes'] for layer in layers) == 1067974656
    assert max(layer['logical_gather_output_bytes'] for layer in layers) == 300386016
    assert dense_local == plan['memory']['original_dense_local_bytes_by_rank']
    # Removing exactly the CPU readonly observer returns the already-reviewed
    # original ignored_params shim AST, including original load/cast/distribute.
    original = ast.parse(shim.ORIGINAL.read_text())
    init = next(node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == 'init_policy')
    init_source = ast.unparse(init)
    observed = entry.observer_tree(shim, init_source)
    class RemoveObserver(ast.NodeTransformer):
        def visit_Expr(self, node):
            return None if ast.unparse(node) == '_packed_reference_observe(source, value)' else self.generic_visit(node)
    restored = RemoveObserver().visit(copy.deepcopy(observed))
    assert ast.dump(restored, include_attributes=False) == ast.dump(shim.initializer_tree(init_source), include_attributes=False)
    sft_source = entry.SFT.read_text()
    changed = entry.training_tree(sft_source)
    class RemoveLifecycle(ast.NodeTransformer):
        def visit_Expr(self, node):
            return None if ast.unparse(node) in ('_packed_owner_begin()', '_packed_owner_end()') else self.generic_visit(node)
    baseline_main = next(node for node in ast.parse(sft_source).body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    restored = RemoveLifecycle().visit(copy.deepcopy(changed))
    assert ast.dump(restored.body[0], include_attributes=False) == ast.dump(baseline_main, include_attributes=False)
    # Exactly one fullweight D2H digest call, dominated by warmup-only validation.
    tree = ast.parse((HERE / 'sft31-packed-layer-owner-full-v1.py').read_text())
    digests = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'digest']
    assert len(digests) == 1
    guards = [node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) == "active['validate']"]
    assert len(guards) == 2 and any(digests[0] is child for node in guards for statement in node.body for child in ast.walk(statement))
    assert sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'all_gather_into_tensor' for node in ast.walk(tree)) == 1
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ('matmul', 'backward', 'save_for_backward') for node in ast.walk(tree)), 'Original owner math/saved slots must remain inherited'
    assert 'torch' not in __import__('sys').modules, 'This metadata/AST proof must not import Torch/model/CUDA'
    report = {'schema': 'sft31_packed_full60_owner_cpu_proof_v1', 'status': 'HEADER_AST_SOURCE_PASS_FULL60_GPU_UNQUALIFIED',
        'source_sha256': plan['source_sha256'], 'plan_sha256': hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        'layers': layers, 'original_dense_local_bytes_by_rank': dense_local, 'resident_packed_bytes': owner.RESIDENT_BYTES,
        'tests': ['Pinned header410 exact original q/scales layouts/60layer sets and all6 paddedN shard lengths',
            'Readonly CPU BF16 observer removal exactly restores reviewed loader shim AST',
            'Removing2lifecycle calls exactly restores unchanged SFT main AST',
            'Only warmup guard permits fullW D2H digest; one layer-entry collective call site',
            'No new matmul/backward/saved-slot code; original owner methods inherited', 'No Torch/model/CUDA import'],
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'GPU_calls': 0, 'training_quality': 'unmeasured'}
    assert report['wall_seconds'] < 110 and report['peak_rss_bytes'] < 1024**3
    with output.open('x') as stream:json.dump(report, stream, indent=2);stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
