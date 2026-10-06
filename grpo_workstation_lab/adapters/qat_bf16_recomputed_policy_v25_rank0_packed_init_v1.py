"""Diagnostic-only factory25 loader; verify every received frozen logical shard."""
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor, Shard

import qat_bf16_recomputed_policy_v1 as original
import qat_bf16_recomputed_policy_v25 as factory25

make_policy = factory25.make_policy
bf16_lora_forward = factory25.bf16_lora_forward
HASH_CHUNK_BYTES = 16 * 2**20
FROZEN_PACKED_WEIGHTS = 410
PROFILE = 'diagnostic_factory25_source0_packed_decode_verified_logical_shards_v1'
_SOURCE_SHA = '5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92'
if factory25.init_policy is not original.init_policy or hashlib.sha256(
        Path(original.__file__).read_bytes()).hexdigest() != _SOURCE_SHA:
    raise ValueError('Exact original factory25 to factory1 loader binding required')


def require(value, message):
    if not value:
        raise ValueError(message)


def mesh_coordinate(mesh):
    require(mesh.device_type == 'cuda' and mesh.ndim == 1 and mesh.size() == 6
        and mesh.mesh.device.type == 'cpu' and mesh.mesh.tolist() == list(range(6)),
        'Only original one-dimensional CUDA mesh ranks0..5 is admitted')
    coordinate = mesh.get_coordinate()
    require(coordinate is not None and len(coordinate) == 1 and coordinate[0] in range(6),
        'Actual original mesh coordinate required')
    return coordinate[0]


def target_metadata(target, mesh):
    require(isinstance(target, DTensor) and target.device_mesh == mesh
        and len(target.placements) == 1 and type(target.placements[0]) is Shard
        and target.placements[0].dim == 0 and target.dtype == torch.bfloat16
        and target.ndim == 2 and not target.requires_grad and target.is_leaf,
        'Original frozen BF16 two-dimensional Shard0 target required')
    n, k = target.shape
    require(n > 0 and k > 0 and k % 64 == 0 and tuple(target.stride()) == (k, 1),
        'Exact original contiguous global weight layout required')
    return {'global_shape': [n, k], 'global_stride': [k, 1], 'dtype': str(target.dtype),
        'placements': [{'kind': 'Shard', 'dim': 0}], 'mesh_ranks': list(range(6)),
        'mesh_device_type': 'cuda', 'requires_grad': False, 'is_leaf': True}


def placeholder_allowed(packed, scheme, target, mesh):
    """Unknown metadata retains the original numerical decompressor."""
    try:
        if mesh_coordinate(mesh) == 0:
            return False
        facts = target_metadata(target, mesh)
        weights = scheme.weights
        strategy = getattr(weights.strategy, 'value', weights.strategy)
        quant_type = getattr(weights.type, 'value', weights.type)
        if not (weights.num_bits == 4 and weights.group_size == 32 and weights.symmetric
                and quant_type == 'int' and strategy == 'group' and weights.actorder is None and not weights.dynamic):
            return False
        n, k = facts['global_shape']
        return (set(packed) == {'weight_packed', 'weight_scale', 'weight_shape'}
            and all(value.device.type == 'cpu' and not value.is_meta for value in packed.values())
            and packed['weight_packed'].dtype == torch.int32
            and tuple(packed['weight_packed'].shape) == (n, k // 8)
            and packed['weight_scale'].dtype == torch.bfloat16
            and tuple(packed['weight_scale'].shape) == (n, k // 32)
            and packed['weight_shape'].dtype in (torch.int32, torch.int64)
            and tuple(packed['weight_shape'].shape) == (2,)
            and packed['weight_shape'].tolist() == [n, k])
    except (AttributeError, TypeError, ValueError):
        return False


def logical_byte_hash(tensor):
    require(not tensor.is_meta and tensor.dtype == torch.bfloat16 and tensor.is_contiguous(),
        'Actual contiguous logical BF16 tensor required for bounded full-byte hashing')
    if tensor.device.type == 'cuda':
        torch.cuda.synchronize(tensor.device)
    require(tensor.device.type in ('cpu', 'cuda'), 'Only CPU/CUDA logical tensors supported')
    raw = tensor.detach().view(torch.uint8).reshape(-1)
    digest = hashlib.sha256()
    for start in range(0, raw.numel(), HASH_CHUNK_BYTES):
        block = raw[start:start + HASH_CHUNK_BYTES].cpu()
        digest.update(memoryview(block.numpy()))
        del block
    return digest.hexdigest()


def source_logical_shards(value, target, mesh):
    """Reference is the original source0 decoded-and-cast tensor, never old evidence."""
    facts = target_metadata(target, mesh)
    require(mesh_coordinate(mesh) == 0 and value.device.type == 'cpu'
        and value.dtype == torch.bfloat16 and list(value.shape) == facts['global_shape']
        and list(value.stride()) == facts['global_stride'], 'Exact original source0 BF16 value required')
    placement = target.placements[0]
    chunks, padding = placement._split_tensor(value, 6, with_padding=True, contiguous=True)
    rows = []
    for rank, chunk in enumerate(chunks):
        logical = Shard._maybe_unpad_tensor_with_sizes(0, chunk, padding, rank, True)
        rows.append({'local_shape': list(logical.shape), 'local_stride': list(logical.stride()),
            'sha256': logical_byte_hash(logical)})
        del logical
    del chunks
    return {**facts, 'source_coordinate': 0, 'logical_shards': rows}


def record_source_reference(verification, name, value, target, mesh):
    require(name not in verification['targets'], 'Every original packed parameter must be unique')
    verification['targets'][name] = target_metadata(target, mesh)
    if mesh_coordinate(mesh) == 0:
        verification['references'][name] = source_logical_shards(value, target, mesh)


def compare_assigned_local(policy, references, targets, mesh):
    rank = mesh_coordinate(mesh)
    require(len(targets) == FROZEN_PACKED_WEIGHTS and set(references) == set(targets),
        'Every original410 packed frozen parameter must have source0 reference bytes')
    result = {}
    for name, reference in references.items():
        parameter = policy.get_parameter(name)
        facts = target_metadata(parameter, mesh)
        require(facts == targets[name] == {key: reference[key] for key in facts},
            'Assigned global metadata differs for ' + name)
        local = parameter._local_tensor
        require(local.device.type == 'cuda' and not local.is_meta and local.grad is None
            and not local.requires_grad and local.is_leaf, 'Actual assigned frozen CUDA logical shard required')
        expected = reference['logical_shards'][rank]
        observed = {'local_shape': list(local.shape), 'local_stride': list(local.stride()),
            'sha256': logical_byte_hash(local)}
        require(observed == expected, 'Assigned logical BF16 shard differs for ' + name)
        result[name] = {**facts, **observed, 'mesh_coordinate': rank, 'logical_bytes': local.numel() * 2}
    return result


def finish_verification(policy, mesh, verification):
    import torch.distributed as dist
    require(dist.is_initialized() and dist.get_world_size() == 6
        and dist.get_rank() == mesh_coordinate(mesh), 'Actual original world6 process identity required')
    payload = [verification['references'] if mesh_coordinate(mesh) == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    rows, error = None, None
    try:
        require(all(type(verification[name]) is int and verification[name] >= 0
            for name in ('placeholder_weights', 'decoded_weights'))
            and verification['placeholder_weights'] + verification['decoded_weights'] == FROZEN_PACKED_WEIGHTS
            and (dist.get_rank() != 0 or verification['decoded_weights'] == FROZEN_PACKED_WEIGHTS),
            'Exact actual packed decode/placeholder counts and original source0 decode required')
        rows = compare_assigned_local(policy, payload[0], verification['targets'], mesh)
    except Exception as failure:
        error = str(failure)
    outcomes = [None] * 6
    dist.all_gather_object(outcomes, {'rank': dist.get_rank(), 'passed': error is None, 'error': error,
        'placeholder_weights': verification['placeholder_weights'], 'decoded_weights': verification['decoded_weights']})
    require([row['rank'] for row in outcomes] == list(range(6)) and all(row['passed'] for row in outcomes),
        'All6 assigned410 logical-weight checks must pass before native forward: ' + str(outcomes))
    policy._rank0_packed_init_verification = {'kind': PROFILE,
        'status': 'all6_source0_reference_vs_assigned410_logical_BF16_shards_verified',
        'rank': dist.get_rank(), 'source_coordinate': 0, 'source_reference_basis': 'original_decode_then_BF16_cast',
        'reference_is_historical_baseline_artifact': False, 'frozen_weight_count': FROZEN_PACKED_WEIGHTS,
        'hash_chunk_bytes': HASH_CHUNK_BYTES, 'local_weights': rows, 'all6_outcomes': outcomes,
        'source0_logical_references': payload[0], 'initializer_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'original_loader_source_sha256': _SOURCE_SHA,
        'initial_LoRA_AdamW_CPU_CUDA_RNG_vs_baseline_verified': False,
        'production_admission': False, 'GPU_peak_or_host_capacity_qualified': False,
        'verification_IO_collectives_and_transients_must_be_charged': True}


def verification_report(policy):
    """Tensor-free local receipt; future parent must bind real owner/source/input bytes."""
    return json.loads(json.dumps(policy._rank0_packed_init_verification))


_tree = ast.parse(inspect.getsource(original.init_policy))
_original_tree = copy.deepcopy(_tree)
_changes = {'packed': 0, 'reference': 0, 'setup': 0, 'finish': 0}


class DiagnosticInitializer(ast.NodeTransformer):
    def visit_Assign(self, node):
        text = ast.unparse(node)
        if text == "value = PackedQuantizationCompressor.decompress(packed, scheme)['weight']":
            _changes['packed'] += 1
            return ast.parse("if placeholder_allowed(packed, scheme, target, mesh):\n"
                "    value = torch.empty(tuple(target.shape), dtype=torch.bfloat16, device='cpu')\n"
                "    verification['placeholder_weights'] += 1\n"
                "else:\n    value = PackedQuantizationCompressor.decompress(packed, scheme)['weight']\n"
                "    verification['decoded_weights'] += 1").body[0]
        if text == 'value = value.to(dtype=torch.bfloat16)':
            _changes['reference'] += 1
            return [node, ast.parse("if source is not None and source not in keys:\n"
                "    record_source_reference(verification, name, value, target, mesh)").body[0]]
        if text == "generator = torch.Generator(device='cpu').manual_seed(7)":
            _changes['setup'] += 1
            return [node, ast.parse("verification = {'targets': {}, 'references': {}, 'placeholder_weights': 0, 'decoded_weights': 0}").body[0]]
        return self.generic_visit(node)

    def visit_Return(self, node):
        if ast.unparse(node) == 'return (policy, mesh)':
            _changes['finish'] += 1
            return [ast.parse('finish_verification(policy, mesh, verification)').body[0], node]
        return self.generic_visit(node)


_tree = DiagnosticInitializer().visit(_tree)
require(_changes == dict.fromkeys(_changes, 1), 'Only exact original packed/cast/initialization/return boundaries may change')
_scope = {**original.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
init_policy = _scope['init_policy']
