"""Zero-step six-rank restore of the first final-V4 native-valued update.

Exported/resumed selected custom-policy scores must be byte equal. This checks
restore behavior; it makes no new custom-forward/native-actor parity claim.
"""
import ast
import inspect
from types import FunctionType

import k6_restore_only_v25 as _native_restore_source_v1
import resum_grpo_training_native_value_v4 as learner
import native_current_density_probe_v1 as native

for name, value in _native_restore_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _native_restore_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _native_restore_source_v1.__dict__:
        code = value.__code__.replace(co_names=tuple('resum_grpo_training_native_value_v4'
            if name == 'qat_recomputed_serial_update_v25' else name for name in value.__code__.co_names))
        function = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

SOURCE_RECORD = learner.SOURCE_RECORD


def initial_native_audit(parity, metadata, source, pins, rollouts):
    import torch
    require(parity.get('kind') == 'resum_grpo_native_current_all_action_audit_v1'
        and parity.get('strict_native_current_behavior_parity_passed') is True
        and parity.get('mean_limit') == .02 and parity.get('max_limit') == .1
        and set(parity.get('audit_receipts', {})) == {str(rank) for rank in range(6)},
        'Original strict all-six native-current audit required')
    expected = {(r.rollout_id, index): (r, segment) for r in rollouts
        for index, segment in enumerate(r.segments)}
    seen, differences = set(), []
    for rank in range(6):
        link = parity['audit_receipts'][str(rank)]
        path = controls.pinned(link['path'], pins)
        require(controls.digest(path) == link['sha256'], 'Original native audit receipt changed')
        receipt = controls.read_json(path)
        require(receipt.get('kind') == 'resum_grpo_native_current_all_action_audit_rank_v1'
            and receipt.get('rank') == rank and receipt.get('source_sha256') == source
            and receipt.get('runtime_contract') == metadata['runtime_contract'], 'Native audit provenance differs')
        for row in receipt['raw_segments']:
            key = (row['rollout_id'], row['segment_index'])
            require(key in expected and key not in seen, 'Original native audit call missing/duplicated')
            seen.add(key)
            rollout, segment = expected[key]
            positions = [index for index, active in enumerate(segment.action_mask) if active]
            behavior = torch.tensor([segment.old_logprobs[index] for index in positions], dtype=torch.float32)
            current = torch.tensor(row['current_logprobs'], dtype=torch.float32)
            require(row['positions'] == positions and row['resum_segment_index'] == segment.resum_segment_index
                and torch.equal(behavior, torch.tensor(row['behavior_logprobs'], dtype=torch.float32))
                and len(current) == len(behavior) and torch.isfinite(current).all(),
                'Original action positions, intervals or immutable behavior changed')
            differences.extend((current - behavior).abs().double().tolist())
    require(seen == set(expected) and len(differences) == learner._GROUP['actions']
        and parity['calls'] == len(expected) and parity['actions'] == len(differences)
        and parity['nonempty_compaction_intervals'] == learner._GROUP['interval_count']
        and abs(sum(differences) / len(differences) - parity['mean_abs_error']) <= 1e-12
        and max(differences) == parity['max_abs_error']
        and sum(differences) / len(differences) <= .02 and max(differences) <= .1,
        'Every original failed/successful call and exact strict audit metrics required')


def preflight(path):
    path = Path(path).resolve()
    manifest = controls.read_json(path)
    require(LAB / 'experiments' in path.parents and manifest.get('kind') == 'resum_native_K6_restore_parent_v1'
        and re.fullmatch(r'RESUMNATIVEK6RESTORE[0-9]+', manifest.get('id', ''))
        and path.parent.name == manifest['id']
        and manifest['unit'] == 'grpo-lab-' + manifest['id'].lower() + '.service'
        and manifest.get('root_restore_evaluation_authorized') is True
        and manifest.get('optimizer_steps') == 0 and manifest.get('optimizer_admission') is False,
        'Exact root-owned first V4 restore-only manifest required')
    pins = manifest['source_sha256']
    for relative in pins:
        controls.pinned(ROOT / relative, pins)
    controls.pinned(__file__, pins)
    source = controls.read_json(controls.pinned(SOURCE_RECORD, pins))['source_sha256']
    require(all(pins.get(relative) == digest for relative, digest in source.items()), 'Final V4 source graph differs')
    native.checkpoint_gate(manifest['current_model_identity'])
    learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    update = Path(manifest['update_dir']).resolve()
    require(LAB / 'experiments' in update.parents and update.is_dir() and not update.name.endswith('.partial'),
        'Actual published first native update required')
    metadata = controls.read_json(controls.pinned(update / 'training_state.json', pins))
    registry = controls.read_json(controls.pinned(manifest['original_update_registry'], pins))
    record = registry.get('admissions', {}).get(str(update))
    require(registry.get('kind') == 'resum_grpo_training_native_value_admissions_v4'
        and isinstance(record, dict) and record.get('status') == 'approved'
        and record['source_sha256'] == source and record['runtime_contract'] == metadata['runtime_contract'],
        'Original final V4 update admission differs')
    review_link = record['independent_review']
    review = controls.read_json(controls.pinned(review_link['path'], pins))
    require(controls.digest(review_link['path']) == review_link['sha256']
        and review['kind'] == 'resum_grpo_training_native_value_v4_source_review'
        and review['status'] == 'pass' and review['source_sha256'] == source
        and review['runtime_contract'] == metadata['runtime_contract'], 'Original source/runtime execution review differs')
    require(set(record['prerequisites']) == {'tiled_cuda', 'backward32k', 'native_current_values', 'resources'},
        'Original strict native update prerequisites differ')
    for link in record['prerequisites'].values():
        require(controls.digest(controls.pinned(link['path'], pins)) == link['sha256'],
            'Original root native update prerequisite changed')
    prepared = controls.pinned(manifest['prepared_rollouts'], pins)
    provenance = controls.pinned(manifest['prepared_provenance'], pins)
    prepared_sha = controls.digest(prepared)
    checkpoint_identity(metadata, source, learner.CONTRACT, prepared_sha)
    runtime = metadata['runtime_contract']
    require(runtime['kind'] == 'resum_grpo_training_native_value_v4'
        and runtime['prepared_sha256'] == prepared_sha and runtime['provenance_sha256'] == controls.digest(provenance)
        and runtime['next_policy_version'] == metadata['policy_version'] and runtime['maximum_segment_tokens'] == 32768
        and runtime['policy_factory'] == 'qat_bf16_recomputed_policy_v25', 'Published final V4 runtime differs')
    learner.verify_preparation(prepared, provenance, controls.CHECKPOINT_SHA)
    rollouts = learner.validate_rollouts(prepared, 'base', controls.CHECKPOINT_SHA, 32768)
    require(any(learner.old.resum.rollout_advantages(rollouts).values()), 'Zero-variance group cannot produce an update')
    learner.old.resum.verify_adapter_manifest(update, metadata['adapter_sha256'])
    for name in ('adapter_model.safetensors', 'adapter_manifest.json', 'adapter_config.json'):
        controls.pinned(update / name, pins)
    config = controls.read_json(update / 'adapter_config.json')
    require(config['r'] == 32 and config['lora_alpha'] == 64 and config['lora_dropout'] == 0
        and config['target_modules'] == ['q_proj', 'v_proj']
        and Path(config['base_model_name_or_path']).resolve() == learner.BASE.resolve()
        and controls.read_json(update / 'adapter_manifest.json')['adapter_dtype'] == 'bfloat16',
        'Actual rank32 BF16 qv export configuration differs')
    parity = None
    for rank in range(6):
        report = controls.read_json(controls.pinned(update / f'update-rank{rank}.json', pins))
        require(report['rank'] == rank and report['optimizer_steps'] == 1
            and report['adapter_sha256'] == metadata['adapter_sha256'] and report['source_sha256'] == source
            and report['contract'] == learner.CONTRACT and report['runtime_contract'] == runtime
            and report['invocation_id'] == record['invocation_id'],
            'Every actual rank needs one final V4 update and the exact published identity')
        if rank == 0:
            parity = report['parity']
            initial_native_audit(parity, metadata, source, pins, rollouts)
        require(report['parity'] == parity, 'All-six strict native audit differs')
        for name, digest in metadata['rank_state_sha256'][str(rank)].items():
            require(controls.digest(controls.pinned(update / f'{name}-rank{rank}.pt', pins)) == digest,
                'Actual saved AdamW/RNG file changed')
    return manifest, metadata, rollouts[0].segments[0]


_restore_tree = ast.parse(inspect.getsource(_native_restore_source_v1._bound_run))
_restore_tree.body[0].name = '_bound_run'
_restore_changes = {'learner': 0, 'frozen_before': 0, 'frozen_after': 0, 'scope': 0}
class FinalRestore(ast.NodeTransformer):
    def visit_Import(self, node):
        for alias in node.names:
            if alias.asname == 'learner' and alias.name.startswith('qat_recomputed_serial_update_'):
                alias.name = 'resum_grpo_training_native_value_v4'
                _restore_changes['learner'] += 1
        return node
    def visit_Assign(self, node):
        if ast.unparse(node.value) == 'learner.factory.init_policy(policy, learner.BASE)':
            _restore_changes['frozen_before'] += 1
            return [node, ast.parse('frozen_base_before = learner.old.frozen_base_fingerprints(policy)').body[0]]
        if ast.unparse(node.targets[0]) == 'after' and ast.unparse(node.value) == 'evaluate()':
            _restore_changes['frozen_after'] += 1
            return [node, ast.parse("require(learner.old.frozen_base_fingerprints(policy) == frozen_base_before, "
                "'Frozen base sentinels changed during restore verification')").body[0]]
        return self.generic_visit(node)
    def visit_Dict(self, node):
        if any(isinstance(key, ast.Constant) and key.value == 'status'
            and isinstance(value, ast.Constant) and value.value == 'restore_only_full_genuine_segment_complete'
            for key, value in zip(node.keys, node.values)):
            _restore_changes['scope'] += 1
            for key, value in {'frozen_base_sentinels_unchanged': True,
                'score_scope': 'exported_vs_resumed_custom_policy_selected_logprobs',
                'custom_forward_native_actor_parity_claim': False}.items():
                node.keys.append(ast.Constant(key)); node.values.append(ast.Constant(value))
        return self.generic_visit(node)
_restore_tree = FinalRestore().visit(_restore_tree)
if any(value != 1 for value in _restore_changes.values()):
    raise ValueError('Pinned first-update zero-step restore structure changed')
exec(compile(ast.fix_missing_locations(_restore_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
