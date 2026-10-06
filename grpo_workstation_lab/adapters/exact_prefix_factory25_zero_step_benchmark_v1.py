"""Isolated zero-step API; root admission/loading remains outside this component.

The frozen V4 learner and checkpoint source graph are never modified. Changed
backbone geometry remains an unqualified gradient surrogate until GPU checks.
"""
import ast
import inspect
import math
from pathlib import Path
import time

import exact_prefix_surrogate_backend_CPU_v1 as backend
import exact_prefix_training_chain_CPU_plan_v2 as planner


# Reuse the sealed sparse backend's complete CPU validation before any rank
# starts a forward. Its per-chain validation otherwise runs inside chain_loss.
_tree = ast.parse(inspect.getsource(backend.chain_loss))
_body = _tree.body[0].body
_start = next(i for i, node in enumerate(_body) if isinstance(node, ast.Assign)
    and ast.unparse(node.targets[0]) == '(tokens, positions, calls)')
_end = next(i for i, node in enumerate(_body) if isinstance(node, ast.Assign)
    and ast.unparse(node.targets[0]) == 'ids')
_validation = ast.parse('def validate_chain(chain):\n    pass\n')
_validation.body[0].body = _body[_start:_end]
exec(compile(ast.fix_missing_locations(_validation), __file__, 'exec'), globals())


def prepare(prepared, provenance, native_current, checkpoint1):
    """CPU strict V4 gates, exact checkpoint1 and linked fresh group2 manifest."""
    import resum_grpo_training_native_value_v4 as learner
    learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    packet = learner.plain_json.loads(learner.SOURCE_RECORD.read_text())
    if any(learner.old.file_sha256(learner.ROOT / name) != digest for name, digest in packet['source_sha256'].items()):
        raise ValueError('Frozen V4 source graph changed')
    records = learner.plain_json.loads(prepared.read_text())
    proof = learner.verify_preparation(prepared, provenance, records[0]['base_checkpoint_sha256'])
    rollouts = learner.validate_rollouts(prepared, records[0]['policy_version'], proof['source_model_sha256'], 32768)
    group = learner.checked_link(proof['complete_group_binding'])
    manifest = learner.checked_link({'path': str(provenance.parent / 'manifest.json'), 'sha256': group['manifest_sha256']})
    if (manifest['iteration'] != 2 or manifest['partition'] != 'train'
        or manifest['binding']['policy']['version'] != records[0]['policy_version']
        or manifest['binding']['policy']['checkpoint'] != records[0]['policy_checkpoint']):
        raise ValueError('Prespecified fresh group2 and exact current policy required')
    metadata = learner.verify_resume(checkpoint1, records[0]['policy_version'], records[0]['policy_checkpoint'],
        proof['source_model_sha256'], learner.old.file_sha256(prepared))
    if metadata['updates_completed'] != 1:
        raise ValueError('Prespecified immutable checkpoint1 required')
    advantages = learner.old.resum.rollout_advantages(rollouts)
    if not any(advantages.values()):
        return {'zero_variance': True, 'optimizer_steps': 0, 'production_admission': False}
    learner.verify_native_values(native_current)
    plan = planner.plan(records, learner._NATIVE_VALUES, learner._GROUP['denominators'],
        learner._GROUP['interval_count'], advantages)
    for chain in plan['chains']:
        validate_chain(chain)
    return {'plan': plan, 'rollouts': rollouts, 'advantages': advantages,
        'checkpoint': checkpoint1, 'checkpoint_metadata': metadata, 'prepared_sha256': learner.old.file_sha256(prepared),
        'prepared_path': prepared, 'native_current_path': native_current,
        'native_current_sha256': learner.old.file_sha256(native_current), 'zero_variance': False,
        'optimizer_steps': 0, 'production_admission': False}


def require_replicated_head(policy):
    """Accept only the audited factory25 root+60-layer six-rank FSDP topology."""
    import torch
    from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state
    from torch.distributed.tensor import DTensor
    head, embedding = policy.lm_head, policy.text_model.embed_tokens
    if (type(head) is not torch.nn.Linear or head.weight is not embedding.weight
        or not isinstance(head.weight, torch.nn.Parameter) or isinstance(head.weight, DTensor)
        or head.weight.requires_grad or head.weight.dtype != torch.bfloat16
        or _get_module_fsdp_state(head) is not None or _get_module_fsdp_state(embedding) is not None
        or head._forward_hooks or head._forward_pre_hooks or head._backward_hooks):
        raise ValueError('Ordinary frozen replicated tied head with no FSDP/hooks required')
    layers = policy.text_model.layers
    states = [_get_module_fsdp_state(module) for module in [policy, *layers]]
    if len(layers) != 60 or any(state is None for state in states) or len({id(state) for state in states}) != 61:
        raise ValueError('Audited root and all60 decoder FSDP boundaries required')
    for state in states:
        if not state._fsdp_param_groups:
            raise ValueError('Expected actual managed FSDP parameters')
        for group in state._fsdp_param_groups:
            if group.mesh_info.mesh.size() != 6 or any(item.sharded_param is head.weight for item in group.fsdp_params):
                raise ValueError('Six-rank mesh and ignored tied embedding/head required')
    return {'ordinary_replicated_head': True, 'tied_ignored_embedding': True, 'FSDP_boundaries': 61,
        'world_size': 6, 'head_chunk_size': 128}


def chain_schedule(plan, rank):
    """One chain or explicit two-token padding per aligned six-rank round."""
    if type(rank) is not int or not 0 <= rank < 6 or not plan['chains']:
        raise ValueError('Nonempty prevalidated plan and exact six-rank index required')
    keys, indices = [], []
    for chain in plan['chains']:
        validate_chain(chain)
        for call in chain['call_slices']:
            keys.append((chain['rollout_id'], call['episode_segment_index']))
            indices.append(call['original_call_index'])
    if len(keys) != len(set(keys)) or indices != list(range(plan['original_calls'])):
        raise ValueError('Every original call must occur exactly once before any forward')
    return [plan['chains'][index] if index < len(plan['chains']) else None
        for index in range(rank, math.ceil(len(plan['chains']) / 6) * 6, 6)]


def backward_round(policy, chain, padding, device):
    """One shared graph, one finite collective, one summed backward per rank."""
    import torch.distributed as dist
    import resum_grpo_training_native_value_v4 as learner
    with learner.old.activation_storage_context('cpu'):
        loss = backend.chain_loss(policy, chain, device) if chain is not None else learner.paper_segment_loss(
            policy, padding[0], padding[1], 0., device)
    learner.old.resum._train_collective_finite_loss(loss, device)
    scalar = loss.detach().item()
    (loss * dist.get_world_size()).backward()
    keys = [] if chain is None else [(chain['rollout_id'], item['episode_segment_index']) for item in chain['call_slices']]
    return scalar, keys


def run(policy, optimizer, inputs, device, audit_directory, source_pins):
    """Benchmark an already restored checkpoint1; never step/export/consume it.

    The caller uses frozen factory25 init_policy/restore_resume and its explicit
    root-owned zero-step admission. This API provides no GPU entrypoint/lease.
    """
    import torch
    import torch.distributed as dist
    import resum_grpo_training_native_value_v4 as learner
    if inputs['zero_variance']:
        return {'status': 'zero_variance_skip', 'optimizer_steps': 0, 'backbone_forwards': 0}
    if dist.get_world_size() != 6 or learner.CONTRACT['policy_factory'] != 'qat_bf16_recomputed_policy_v25':
        raise ValueError('Exactly six ranks and unchanged factory25 required')
    rank = dist.get_rank()
    plan = inputs['plan']
    if (learner.old.file_sha256(inputs['prepared_path']) != inputs['prepared_sha256']
        or learner.old.file_sha256(inputs['native_current_path']) != inputs['native_current_sha256']
        or plan != planner.plan(learner.plain_json.loads(inputs['prepared_path'].read_text()),
            learner._NATIVE_VALUES, learner._GROUP['denominators'], learner._GROUP['interval_count'], inputs['advantages'])):
        raise ValueError('Benchmark plan or exact prepared/native inputs changed')
    schedule = chain_schedule(plan, rank)
    geometry = require_replicated_head(policy)
    expected = {(chain['rollout_id'], call['episode_segment_index']) for chain in plan['chains'] for call in chain['call_slices']}
    if expected != set(learner._NATIVE_VALUES):
        raise ValueError('Complete verified native map must precede benchmark')
    before = learner.adapter_checksum(learner.old.resum.adapter_state(policy))
    if before != inputs['checkpoint_metadata']['adapter_sha256']:
        raise ValueError('Restored adapter differs from immutable checkpoint1')
    base_before = learner.old.frozen_base_fingerprints(policy)
    learner._AUDIT_DIRECTORY = Path(audit_directory)
    learner._ACTIVE_ADMISSION = {'runtime_contract': {'policy_version': inputs['rollouts'][0].policy_version},
        'source_sha256': source_pins, 'isolated_zero_step_context_not_training_admission': True}
    original = learner.serialized_segment_schedule(inputs['rollouts'], inputs['advantages'], rank=rank, world_size=6)
    parity = learner.audit_rollout_parity(policy, original, device)
    padding = (inputs['rollouts'][0], learner.old.resum.Segment(
        inputs['rollouts'][0].segments[0].input_ids[:2], (False, True), (None, 0.),
        inputs['rollouts'][0].segments[0].resum_segment_index))
    optimizer.zero_grad(set_to_none=True)
    learner._ACCUMULATED = set(); learner._OPTIMIZER_STEPS = 0
    if torch.device(device).type == 'cuda': torch.cuda.synchronize(device)
    started = time.monotonic(); losses = []
    for chain in schedule:
        scalar, keys = backward_round(policy, chain, padding, device)
        if learner._ACCUMULATED.intersection(keys): raise RuntimeError('Original call accumulated twice')
        learner._ACCUMULATED.update(keys); losses.append(scalar)
    if torch.device(device).type == 'cuda': torch.cuda.synchronize(device)
    seconds = time.monotonic() - started
    gathered = [None] * 6; dist.all_gather_object(gathered, sorted(learner._ACCUMULATED))
    all_keys = [key for keys in gathered for key in keys]
    if len(all_keys) != len(set(all_keys)) or set(all_keys) != expected:
        raise RuntimeError('Zero-step benchmark must cover every original call exactly once')
    learner.old.assert_frozen_base(policy)
    if learner.old.frozen_base_fingerprints(policy) != base_before or learner.adapter_checksum(
        learner.old.resum.adapter_state(policy)) != before:
        raise RuntimeError('Benchmark changed immutable base or adapter')
    gradients = [parameter.grad for parameter in policy.parameters() if parameter.requires_grad]
    finite = torch.tensor(int(bool(gradients) and all(item is not None for item in gradients)), device=device)
    norm_sq = torch.zeros((), dtype=torch.float64, device=device)
    for gradient in gradients:
        if gradient is not None:
            local = gradient.to_local() if hasattr(gradient, 'to_local') else gradient
            finite *= int(torch.isfinite(local).all()); norm_sq += local.double().square().sum()
    dist.all_reduce(finite, op=dist.ReduceOp.MIN); dist.all_reduce(norm_sq, op=dist.ReduceOp.SUM)
    if not finite.item() or not math.isfinite(norm_sq.item()) or norm_sq.item() <= 0:
        raise RuntimeError('Missing/nonfinite/zero benchmark gradient')
    # A benchmark never leaves the frozen learner's complete-group step barrier
    # armed. This process supplies diagnostic gradients only.
    learner._ACCUMULATED = set(); learner._ADAPTER_BEFORE = None
    return {'status': 'isolated_zero_step_backward_complete', 'rank': rank, 'optimizer_steps': 0,
        'checkpoint_updates_completed': 1, 'group_iteration': 2, 'training_macro_rounds': len(schedule),
        'training_finite_collectives': len(schedule), 'training_backwards': len(schedule),
        'real_chain_forwards': sum(chain is not None for chain in schedule), 'losses': losses,
        'backward_seconds': seconds, 'grad_norm': math.sqrt(norm_sq.item()), 'original_native_audit': parity,
        'head_geometry': geometry, 'source_sha256': source_pins, 'prepared_sha256': inputs['prepared_sha256'],
        'native_current_sha256': inputs['native_current_sha256'], 'production_admission': False,
        'exact_native_backward_claim': False, 'BF16_gradient_geometry_qualified': False,
        'end_to_end_half_elapsed_verified': False}
