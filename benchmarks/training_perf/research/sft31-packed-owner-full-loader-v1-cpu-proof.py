"""Source and checkpoint-header metadata checks; no Torch or real policy import."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import struct
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MetaParameter:
    def __init__(self, shape, trainable=False):
        self.shape, self.dtype = tuple(shape), 'torch.bfloat16'
        self.requires_grad, self.is_meta = trainable, True


class MetaLayer:
    def __init__(self):
        self.projections, self.other = [], []

    def parameters(self):
        return [module.weight for module in self.projections] + self.other


class MetadataFixture:
    def __init__(self, targets, config, embedding_shape):
        self.config = SimpleNamespace(layer_types=config['layer_types'])
        self.text_model = SimpleNamespace(layers=[MetaLayer() for _ in range(60)],
                                          embed_tokens=SimpleNamespace(weight=MetaParameter(embedding_shape)))
        self.lm_head = SimpleNamespace(weight=self.text_model.embed_tokens.weight)
        self.modules, self.other = {}, {'text_model.embed_tokens.weight': self.lm_head.weight}
        for stem, n, k in targets:
            layer = int(stem.split('.')[3])
            name = stem.replace('model.language_model.', 'text_model.')
            lora = stem.endswith(('.q_proj', '.v_proj'))
            if lora:
                for suffix, shape in (('lora_A.weight', (32, k)), ('lora_B.weight', (n, 32))):
                    value = MetaParameter(shape, True)
                    self.other[name + '.' + suffix] = value
                    self.text_model.layers[layer].other.append(value)
                name += '.base_layer'
            module = SimpleNamespace(weight=MetaParameter((n, k)), bias=None,
                _actor_native_marlin_spec={'shape': (n, k), 'layer': layer, 'stem': stem})
            self.modules[name] = module
            self.text_model.layers[layer].projections.append(module)
        for index, layer in enumerate(self.text_model.layers):
            value = MetaParameter((config['hidden_size'],))
            self.other[f'text_model.layers.{index}.input_layernorm.weight'] = value
            layer.other.append(value)

    def named_modules(self):
        return self.modules.items()

    def named_parameters(self):
        return [(name + '.weight', module.weight) for name, module in self.modules.items()] + list(self.other.items())

    def state_dict(self):
        return {**dict(self.named_parameters()), 'lm_head.weight': self.lm_head.weight}


def main():
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    os.sched_setaffinity(0, {32, 33})
    began = time.monotonic()
    shim_path = HERE / 'sft31-packed-owner-full-loader-v1.py'
    shim = runpy.run_path(str(shim_path))
    original_path = shim['ORIGINAL']
    original_module = ast.parse(original_path.read_text())
    original = next(n for n in original_module.body if isinstance(n, ast.FunctionDef) and n.name == 'init_policy')
    source = ast.get_source_segment(original_path.read_text(), original)
    changed = shim['initializer_tree'](source)

    class Restore(ast.NodeTransformer):
        def visit_Assign(self, node):
            if ast.unparse(node) == '_packed_ignored = _packed_owner_prepare(policy, mesh)':
                return None
            return self.generic_visit(node)

        def visit_Call(self, node):
            if ast.unparse(node) == 'fully_shard(layer, mesh=mesh, ignored_params=_packed_owner_layer_ignored(layer, _packed_ignored))':
                node.keywords = node.keywords[:-1]
            elif ast.unparse(node) == 'fully_shard(policy, mesh=mesh, ignored_params={tied} | _packed_ignored)':
                node.keywords[-1].value = ast.parse('{tied}', mode='eval').body
            return self.generic_visit(node)

    recovered = Restore().visit(copy.deepcopy(changed))
    assert ast.dump(recovered, include_attributes=False) == ast.dump(ast.parse(source), include_attributes=False)
    assert hashlib.sha256(original_path.read_bytes()).hexdigest() == shim['ORIGINAL_SHA']
    assert sha(shim['PREPARE']) == shim['PREPARE_SHA']
    marker = object()
    namespace = {'__name__': 'metadata_fixture_only', 'shared_global_marker': marker}
    exec(compile(ast.Module(body=[copy.deepcopy(original)], type_ignores=[]), str(original_path), 'exec'), namespace)
    original_function = namespace['init_policy']
    def never_make_policy(base):
        raise AssertionError('Actual policy creation forbidden in this proof')
    factory = SimpleNamespace(__file__=str(shim['FACTORY25']), init_policy=original_function,
                              make_policy=never_make_policy, bf16_lora_forward=never_make_policy)
    prepare_namespace = {'__name__': 'prepare_metadata_only'}
    prepare_source = ast.parse(shim['PREPARE'].read_text())
    prepare_node = next(n for n in prepare_source.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_ignored_projection_shards')
    exec(compile(ast.Module(body=[copy.deepcopy(prepare_node)], type_ignores=[]), str(shim['PREPARE']), 'exec'), prepare_namespace)
    isolated = shim['setup'](SimpleNamespace(init_policy=original_function), factory,
                             prepare_namespace['prepare_ignored_projection_shards'])
    assert factory.init_policy is original_function and '_packed_owner_prepare' not in namespace
    assert isolated.init_policy.__globals__['shared_global_marker'] is marker
    assert isolated.make_policy is never_make_policy and not isolated.production_admission and not isolated.packed_transport_installed

    base = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
    config = json.loads((base / 'config.json').read_text())['text_config']
    with (base / 'model.safetensors').open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        assert length <= 2**20
        header_bytes = stream.read(length)
    header = json.loads(header_bytes)
    targets = []
    for name, value in header.items():
        if name.startswith('model.language_model.layers.') and name.endswith('.weight_packed'):
            stem = name.removesuffix('.weight_packed')
            n, packed_k = value['shape']; k = packed_k * 8
            assert value['dtype'] == 'I32'
            assert header[stem + '.weight_scale']['dtype'] == 'BF16'
            assert header[stem + '.weight_scale']['shape'] == [n, k // 32]
            targets.append((stem, n, k))
    assert len(targets) == 410 and config['num_hidden_layers'] == 60
    assert config['layer_types'] == (['sliding_attention'] * 5 + ['full_attention']) * 10
    old_proof_path = HERE / 'sft31-layer-backward-owner-v1-cpu-checks.json'
    old_proof = json.loads(old_proof_path.read_text())
    assert old_proof['status'] == 'PASS' and old_proof['projection_count'] == 410 and old_proof['layer_count'] == 60
    assert hashlib.sha256(header_bytes).hexdigest() == old_proof['checkpoint_header_sha256']
    dense_bytes, layer_sets = [], None
    for rank in range(6):
        policy = MetadataFixture(targets, config, header['model.language_model.embed_tokens.weight']['shape'])
        def prepare_metadata(policy, mesh):
            assert mesh.size() == 6
            ignored = set()
            for module in policy.modules.values():
                n, k = module.weight.shape
                value = MetaParameter((n, k))
                value.local_shape = (min(math.ceil(n / 6), max(0, n - rank * math.ceil(n / 6))), k)
                value.placements = ('Shard(0)',)
                module.weight = value
                ignored.add(value)
            return ignored
        before = shim['state_shape_signature'](policy)
        ignored = shim['prepare_exact_targets'](policy, SimpleNamespace(size=lambda: 6), prepare_metadata)
        assert before == shim['state_shape_signature'](policy)
        assert policy.lm_head.weight is policy.text_model.embed_tokens.weight
        sets = [shim['ignored_in_layer'](layer, ignored) for layer in policy.text_model.layers]
        assert [len(items) for items in sets] == [7 if kind == 'sliding_attention' else 6 for kind in config['layer_types']]
        assert len(set.union(*sets)) == 410 and sum(map(len, sets)) == 410
        assert len(ignored | {policy.lm_head.weight}) == 411
        assert not any(value.requires_grad for value in ignored)
        dense_bytes.append(sum(math.prod(value.local_shape) * 2 for value in ignored))
        layer_sets = [len(items) for items in sets]
    # An unchanged-shape replacement of a trainable parameter must be rejected.
    policy = MetadataFixture(targets, config, header['model.language_model.embed_tokens.weight']['shape'])
    def corrupt_nonprojection(policy, mesh):
        key = next(name for name in policy.other if name.endswith('lora_A.weight'))
        policy.other[key] = MetaParameter(policy.other[key].shape, True)
        return {module.weight for module in policy.modules.values()}
    try:
        shim['prepare_exact_targets'](policy, SimpleNamespace(size=lambda: 6), corrupt_nonprojection)
    except ValueError as exc:
        assert 'nonprojection' in str(exc)
    else:
        raise AssertionError('Nonprojection Parameter replacement accepted')
    assert 'torch' not in sys.modules
    report = {'status': 'CPU_SOURCE_METADATA_PASS', 'scope': 'Header-backed pure Python metadata fixture, six fake shard ranks, isolated AST initializer construction; no real policy/FSDP/DTensor/load execution.',
        'original_loader_AST_recovered_exact': True, 'seed7_decompress_BF16_distribute_strictassign_buffers_sentinels_return_unchanged': True,
        'projection_count': 410, 'layer_count': 60, 'per_layer_ignored_count': layer_sets,
        'root_ignored_count_including_tied': 411, 'all_fixture_global_state_shapes_keys_dtypes_preserved': True,
        'tied_head_identity_preserved': True, 'nonprojection_identity_corruption_rejected': True,
        'initializer_namespace_isolated': True, 'packed_transport_installed': False,
        'original_dense_local_bytes_by_rank': dense_bytes,
        'additional_packed_resident_bytes_per_rank': sum(math.ceil(n / 6) * k * 9 // 16 for _, n, k in targets),
        'checkpoint_header_bytes_read': length, 'checkpoint_header_sha256': hashlib.sha256(header_bytes).hexdigest(),
        'payload_bytes_read': 0, 'source_sha256': {str(p): sha(p) for p in (Path(__file__), shim_path, original_path, shim['FACTORY25'], shim['PREPARE'], base/'config.json', old_proof_path)},
        'target_shapes': {stem: [n, k] for stem, n, k in targets},
        'torch_GPU_Docker_HTTP_import_or_launch': False, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'elapsed_seconds': time.monotonic() - began}
    path = HERE / 'sft31-packed-owner-full-loader-v1-cpu-proof.json'
    with path.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({'path': str(path), 'sha256': sha(path), 'status': report['status'],
                      'elapsed_seconds': report['elapsed_seconds'], 'peak_rss_bytes': report['peak_rss_bytes']}))


if __name__ == '__main__':
    main()
