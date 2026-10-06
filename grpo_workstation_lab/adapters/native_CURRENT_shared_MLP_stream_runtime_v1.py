"""Controlled CURRENT source/state adapter; ROOT supplies ownership and backing.

No execution, torch, provider, descriptor or GPU action occurs on import.
The original V6 loop/objective/clip/guardedStep/export/history are retained.
"""
import ast
import copy
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
PACKET = LAB / 'reports/native_CURRENT_shared_MLP_stream_v1_CPU_candidate.json'
PROFILE = 'controlled_CURRENT_V6_shared_host_MLP_four_stable_streams_v1'
GROUP5_SHA = {'rollouts': '7915dc29b6a4bfff31aa2e4d42e7782861f341aa9f423fda02819a19d099f992',
    'provenance': '1e00281e7eac1eccbe3028f8ad19565230ea157ee499600bad074efdd9d8d2a5',
    'native_current_values': '358181905569c56a859dcab11495aad6371d43641ef3a38f5dbecf91a1dc5fe8'}
BASE_QUALIFICATION = {'path': str(LAB / 'reports/ROOT_actual_BASE_shared_host_MLP_stream_cycle_qualification_v1.json'),
    'sha256': '23ec69d0ec9221cce406594963a703f06d422aa7193db299539fd16d4cc2e0d7'}
ORIGINAL_GATE = {'path': str(LAB / 'reports/ROOT_actual_native_P4_group5_original_CPU_source_gate_v1.json'),
    'sha256': 'ba89847c24a3331f3a35b6d6f2e8c0c8d358472bf11495a1197f547a9b3b261a'}
DELTA = {'kind': 'resum_grpo_training_native_value_v6_CURRENT_shared_MLP_stream_v1',
    'native_storage_profile': PROFILE, 'controlled_CURRENT_maximum_segment_tokens': 8767,
    'native_cpu_cache_scope': 'original_one_current_layer_baseline_or_one_owner_shared_readonly_candidate',
    'candidate_frozen_storage': 'caller_owned_sealed_shared_CPU410_dense240_prepared',
    'candidate_MLP_GPU_cache': 'lazy_one_current_layer_original_full_BF16_operands',
    'candidate_backward_attention': 'four_stable_streams_original_V8_arithmetic_ordered_drains',
    'step_export_fresh_attention': 'original_V8', 'changed_profile32768_qualified': False,
    'COMMON_deterministic_algorithms': True, 'COMMON_warn_only': False, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def require(value, message):
    if not value: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(spec):
    require(set(spec) == {'path', 'sha256'} and sha(spec['path']) == spec['sha256'], 'Exact saved source/state link required')
    return json.loads(Path(spec['path']).read_text())


def bound(function, namespace):
    result = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def update_tree(original):
    """Insert only scope closure before inspection and a raw gate before clip."""
    tree = copy.deepcopy(original._step_tree)
    counts = {'close': 0, 'gate': 0}
    for node in ast.walk(tree):
        if not hasattr(node, 'body') or not isinstance(node.body, list): continue
        for index, statement in reversed(list(enumerate(node.body))):
            if not isinstance(statement, ast.Assign): continue
            target = ast.unparse(statement.targets[0])
            if target == 'gradients':
                node.body.insert(index, ast.parse('_current_runtime.close_backward()').body[0]); counts['close'] += 1
            elif target == 'output' and isinstance(statement.value, ast.Dict):
                node.body.insert(index + 1, ast.parse('_current_runtime.before_clip(policy, optimizer, device, output, args)').body[0])
                counts['gate'] += 1
    require(counts == {'close': 1, 'gate': 1}, 'Exactly original post-loop and preclip seams required')
    return ast.fix_missing_locations(tree)


def original_compatibility(original, namespace, directory, earned_original_gate=None):
    """Validate unchanged original V6 metadata; do not edit or relabel it."""
    original.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    state = json.loads((directory / 'training_state.json').read_text())
    require(state['contract'] == original.CONTRACT and state['updates_completed'] == 4
        and state['policy_version'] == 'native-p4', 'This controlled proof restores genuine original P4')
    if earned_original_gate is None:
        original.verify_resume(directory, state['policy_version'], state['adapter_sha256'], state['base_sha256'], '0' * 64)
    else:
        gate = earned_gate(earned_original_gate)
        ready = gate['actual_original_CPU_ready']
        require(Path(gate['spec']['resume']).resolve() == directory.resolve()
            and ready['runtime_contract']['resume_state_sha256'] == sha(directory / 'training_state.json')
            and ready['runtime_contract']['policy_version'] == state['policy_version']
            and checked(ready['gate']['source_candidate'])['source_sha256'] == state['source_sha256'],
            'Earned ROOT original P4 source/state identity must match immutable metadata')
    return {'kind': 'native_CURRENT_shared_MLP_stream_original_V6_compatibility_v1',
        'checkpoint': str(directory.resolve()), 'training_state': {'path': str(directory / 'training_state.json'),
            'sha256': sha(directory / 'training_state.json')}, 'original_contract': state['contract'],
        'original_source_sha256': state['source_sha256'], 'successor_contract': namespace['CONTRACT'],
        'successor_source_packet': {'path': str(PACKET), 'sha256': sha(PACKET)},
        'adapter_sha256': state['adapter_sha256'], 'rank_state_sha256': state['rank_state_sha256'],
        'updates_completed': 4, 'applied_prepared_sha256': state['applied_prepared_sha256'],
        'original_resume_CPU_gate': earned_original_gate,
        'checkpoint_files_changed': False, 'production_admission': False, 'campaign_counter_mutations': 0}


def earned_gate(spec):
    gate = checked(spec)
    require(spec == ORIGINAL_GATE and gate['kind'] == 'ROOT_actual_native_P4_group5_original_CPU_source_gate_v1'
        and gate['CUDA_initialized'] is False and gate['GPU_actions'] == 0
        and gate['checkpoint_payload_hashing_only'] is True
        and gate['actual_original_CPU_ready']['status'] == 'complete_native_K6_strict_CPU_gate_pass',
        'Exact saved ROOT original CPU source/state gate required')
    return gate


def execution_profile(args):
    return {'profile': PROFILE, 'arm': args.controlled_arm, 'campaign_counter_mutations': 0,
        'new_rollouts': 0, 'comparison_tolerance': None, 'source_packet': {'path': str(PACKET), 'sha256': sha(PACKET)}}


class CurrentRuntime:
    def __init__(self, args, manifest, original):
        self.args, self.manifest, self.original = args, manifest, original
        self.namespace = {**vars(original), '__name__': PROFILE}
        for name, value in vars(original).items():
            if isinstance(value, FunctionType) and value.__globals__ is vars(original):
                self.namespace[name] = bound(value, self.namespace)
        self.namespace.update(SOURCE_RECORD=PACKET, ADMISSIONS=Path(manifest['admission_registry']),
            _BASE_CONTRACT={**original._BASE_CONTRACT, **DELTA}, CONTRACT={**original.CONTRACT, **DELTA},
            _current_runtime=self)
        self.loop = None; self.storage = self.observer = self.provider = None
        self.initial = None; self.closed = False; self.gated = False
        self.profile = None; self.stream_state = None; self.selected = []; self.rounds = 0
        self.ready_link = None
        self.factory_stack = ExitStack()
        self._configure = self.namespace['configure_policy_factory']
        self._restore = self.namespace['restore_resume']
        self._backward = self.namespace['backward_segment']
        self._step = self.namespace['guarded_optimizer_step']
        self._runtime_contract = self.namespace['runtime_contract']
        self.namespace.update(configure_policy_factory=self.configure, verify_resume=self.verify_resume,
            restore_resume=self.restore, backward_segment=self.backward, guarded_optimizer_step=self.step,
            runtime_contract=self.runtime_contract)
        exec(compile(update_tree(original), __file__, 'exec'), self.namespace)

    def runtime_contract(self, args):
        return {**self._runtime_contract(args), 'controlled_CURRENT_execution': execution_profile(args)}

    def verify_resume(self, path, version, checkpoint, base_sha, prepared_sha):
        state = json.loads((path / 'training_state.json').read_text())
        if state['contract'] == self.namespace['CONTRACT']:
            return self.namespace['_same_contract_resume'](path, version, checkpoint, base_sha, prepared_sha)
        receipt = checked(self.manifest['original_resume_compatibility'])
        require(receipt == original_compatibility(self.original, self.namespace, path, receipt.get('original_resume_CPU_gate')),
            'Explicit complete original V6 profile compatibility required')
        return self.original.verify_resume(path, version, checkpoint, base_sha, prepared_sha)

    def configure(self, name):
        require(name == 'qat_bf16_recomputed_policy_v25', 'Original factory25 only')
        self._configure(name)
        if self.args.controlled_arm != 'candidate': return
        require(self.provider is None, 'One caller-owned shared factory required')
        import BASE_shared_host_MLP_stream_cycle_common_v1 as common
        import BASE_shared_host_backward_comparison_v1 as comparison
        import qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1 as caller
        from shared_frozen_native_provider_v1 import ReadonlySharedProvider
        qualified = checked(self.manifest['actual_BASE_cycle_qualification'])
        require(self.manifest['actual_BASE_cycle_qualification'] == BASE_QUALIFICATION
            and qualified['actual_BASE_full144_correctness_qualified'] is True, 'Earned actual full BASE storage/stream proof required')
        common.stream_runtime_gates(self.manifest); common.mlp_runtime_gates(self.manifest)
        artifact = Path(self.manifest['resource_request']['artifact_root'])
        owner = json.loads((artifact / 'parent_owned_v1.json').read_text())
        # Reuse exact original READY/creator source, owner, seals and hash predicates.
        self.ready_link, ready = common.ready_gate(self.manifest, owner)
        self.provider = ReadonlySharedProvider(checked(self.manifest['shared_backing_plan']), ready['fd_links'], owner)
        self.observer = comparison.PreparedObserver(self.provider.prepared)
        self.storage = caller.setup_shared_host_mlp_cache(self.provider.dense, self.observer, self.provider,
            sha(self.manifest['shared_backing_ready_path']))
        self.namespace['factory'] = self.storage.factory
        self.factory_stack.enter_context(caller.factory_scope(self.storage))
        require(self.memory_gate()['whole_CPU_cache_memory_eligible'], 'Actual CURRENT owner host cap/reserve required before views')
        dense = checked(ready['build_receipts']['dense'])['raw_hashes']['tensor_sha256']
        require(set(dense) == set(self.provider.plan['specs']) and len(dense) == 410, 'All410 exact creator dense hashes required')
        from BASE_shared_host_cycle_worker_v1 import tensor_sha
        for key, spec in self.provider.plan['specs'].items():
            value = self.provider.dense(key, spec)
            require(tensor_sha(value) == dense[key], 'Original shared frozen dense bytes changed')
            del value

    def state(self, optimizer, device):
        from k6_restore_only_v1 import state_summary
        torch = self.namespace['torch']
        return {'optimizer': state_summary(optimizer.state_dict()),
            'rng': state_summary({'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device)})}

    def memory_gate(self):
        from BASE_shared_host_cycle_worker_v1 import actual_memory_gate
        artifact = Path(self.manifest['resource_request']['artifact_root'])
        owner = json.loads((artifact / 'parent_owned_v1.json').read_text())
        gate = bound(actual_memory_gate, {**actual_memory_gate.__globals__, '_SCOPE': {'ready': {'owner': owner}}})
        return gate({'cache_owner_expectation': {'unit': self.manifest['unit'], 'artifact_root': str(artifact)}})

    def require_ready_unchanged(self):
        if self.ready_link is not None:
            ready = checked(self.ready_link)
            for receipt in ready['build_receipts'].values(): checked(receipt)

    def restore(self, policy, optimizer, path, rank, device):
        self._restore(policy, optimizer, path, rank, device)
        torch = self.namespace['torch']
        from k6_restore_only_v1 import state_summary
        actual = self.state(optimizer, device)
        expected = state_summary(torch.load(path / f'optimizer-rank{rank}.pt', map_location=device, weights_only=True))
        saved_rng = torch.load(path / f'rng-rank{rank}.pt', map_location='cpu', weights_only=True)
        expected_rng = state_summary(saved_rng)
        require(actual['optimizer'] == expected and expected['tensor_count'] > 0
            and set(expected['optimizer_step_values']) == {4.} and actual['rng'] == expected_rng,
            'Exact actual nonempty AdamW4 and rank CPU/CUDA RNG restoration required')
        metadata = json.loads((path / 'training_state.json').read_text())
        require(self.namespace['adapter_checksum'](self.namespace['old'].resum.adapter_state(policy))
            == metadata['adapter_sha256'], 'Actual current P4 adapter bytes must restore before native audit')
        self.initial = actual

    def backward(self, policy, rollout, segment, advantage, device):
        require(self.initial is not None and not self.closed, 'Restore P4 before the complete original backward')
        if self.loop is None:
            import qat_native_marlin_short_CPU_cache_scope_v1 as original_profile
            inputs = {'rollouts': self.namespace['_GROUP']['rollouts']}
            self.loop = ExitStack()
            if self.args.controlled_arm == 'candidate':
                import BASE_shared_host_MLP_stream_attention_caller_v1 as streams
                import BASE_shared_host_MLP_stream_cycle_common_v1 as common
                import qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1 as caller
                self.stream_state = self.loop.enter_context(streams.attention_scope(policy, device, enabled=True,
                    qualification=common.stream_runtime_gates(self.manifest)))
                self.loop.enter_context(caller.backward_scope(self.storage, self.observer))
                self.profile = self.loop.enter_context(self.observer.scope(inputs, True))
            else:
                self.profile = self.loop.enter_context(original_profile.cache_scope(inputs, False))
            old = self.namespace['old'].resum
            original_selected = old.selected_logprobs
            def observed(hidden, head, ids, positions, **kwargs):
                scores = original_selected(hidden, head, ids, positions, **kwargs)
                self.selected.append({'input_ids_sha256': original_profile._tensor_sha(ids.detach().cpu()),
                    'action_positions_sha256': original_profile._tensor_sha(positions.detach().cpu()),
                    'selected_output_sha256': original_profile._tensor_sha(scores.detach().cpu()),
                    'selected_output_dtype': str(scores.dtype), 'selected_output_shape': list(scores.shape),
                    'head_chunk_size': kwargs['chunk_size'], 'softcap': kwargs['softcap']})
                return scores
            old.selected_logprobs = observed
            self.loop.callback(setattr, old, 'selected_logprobs', original_selected)
        self.rounds += 1
        return self._backward(policy, rollout, segment, advantage, device)

    def close_backward(self):
        require(self.loop is not None and not self.closed and self.rounds == 24, 'Exactly original24 complete macro rounds required')
        self.loop.close(); self.closed = True
        if self.storage is not None:
            import qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1 as caller
            import BASE_shared_host_MLP_stream_attention_caller_v1 as streams
            caller.clear_before_step(self.storage); streams.require_closed()
            require(self.stream_state['all61_original_configs_restored'] is True, 'All original configs must restore before inspection')
            self.require_ready_unchanged()
        require(len(self.profile['prepared_buffers']) == 240 and len(self.selected) == 24,
            'All240 original packed groups and all24 scheduled selected outputs required')

    def before_clip(self, policy, optimizer, device, output, args):
        require(self.closed and not self.gated and self.state(optimizer, device) == self.initial,
            'Scope closure and exact unchanged AdamW4/RNG required before gradient gate')
        from exact_prefix_factory25_zero_step_worker_v1 import save_gradients
        from exact_prefix_factory25_same_state_worker_v1 import compare_gradients
        from learner_suffix_discriminator_v2 import atomic_new_json
        torch, dist = self.namespace['torch'], self.namespace['dist']
        memory = self.memory_gate()
        capacity = torch.tensor(int(memory['whole_CPU_cache_memory_eligible']), device=device)
        dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
        require(capacity.item(), 'All six actual CURRENT owner host capacity predicates must pass beforeStep')
        directory = Path(self.manifest['resource_request']['artifact_root']) / args.controlled_arm / 'preclip'
        require(directory.is_dir(), 'ROOT must create exact new preclip directory before startup')
        rank = dist.get_rank()
        gradients = save_gradients(policy, optimizer, directory, rank, output)
        row = {'kind': 'native_CURRENT_shared_MLP_stream_preclip_rank_v1', 'rank': rank,
            'arm': args.controlled_arm, 'runtime_contract': output['runtime_contract'],
            'source_sha256': output['source_sha256'], 'losses': output['losses'], 'grad_norm': output['grad_norm'],
            'rounds': output['rounds'], 'real_segments': output['real_segments'], 'parity': output['parity'],
            'initial_state': self.initial, 'diagnostic_gradients': gradients,
            'prepared_buffers': self.profile['prepared_buffers'], 'selected_outputs': self.selected,
            'actual_four_stream_scope': self.stream_state, 'scope_closed_before_inspection': self.closed,
            'actual_shared_backing_READY': self.ready_link,
            'candidate_optimizer_steps_at_comparison': self.namespace['_OPTIMIZER_STEPS'],
            'actual_memory': memory, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device),
            'manifest_sha256': sha(args.runtime_manifest), 'invocation_id': os.environ['INVOCATION_ID']}
        comparison = None
        if args.controlled_arm == 'candidate':
            closure = checked(self.manifest['original_CURRENT_baseline_closure'])
            require(closure['kind'] == 'ROOT_actual_CURRENT_baseline_before_candidate_v1' and closure['status'] == 'pass'
                and closure['source_sha256'] == row['source_sha256'] and closure['original_worker_epoch_gone'] is True
                and closure['selected_GPU_apps_absent'] is True and closure['raw_gradients_rehashed'] is True
                and set(closure['all6_preclip']) == set(map(str, range(6))), 'Actual ROOT original CURRENT baseline closure required')
            baseline_manifest, baseline_owner = checked(closure['manifest']), checked(closure['owner'])
            terminal = checked(closure['terminal'])
            ended = closure['ended_lease']
            require(ended['ended'] is True and ended['id'] == baseline_manifest['id']
                and ended['unit'] == baseline_owner['unit'] and ended['main_pid_at_launch'] == str(baseline_owner['main_pid'])
                and ended['terminal_proof'] == closure['terminal']['path']
                and ended['terminal_proof_sha256'] == closure['terminal']['sha256']
                and terminal['original_owner'] == baseline_owner and terminal['actual_terminal']['state'] == 'inactive'
                and terminal['actual_terminal']['main_pid'] == 0
                and sha(closure['closure_helper']['path']) == closure['closure_helper']['sha256']
                and self.manifest['source_sha256'].get(str(Path(closure['closure_helper']['path']).relative_to(ROOT)))
                    == closure['closure_helper']['sha256'],
                'Exact ROOT baseline lease closure and source helper required')
            baseline = checked(closure['all6_preclip'][str(rank)])
            require(baseline['kind'] == row['kind'] and baseline['arm'] == 'baseline'
                and baseline['rank'] == rank and baseline['manifest_sha256'] == closure['manifest']['sha256']
                and baseline['invocation_id'] == baseline_owner['invocation_id'] and baseline['source_sha256'] == row['source_sha256']
                and baseline_owner['invocation_id'] != row['invocation_id']
                and baseline_owner['unit'] != self.manifest['unit'] and baseline_manifest['id'] != self.manifest['id']
                and baseline['candidate_optimizer_steps_at_comparison'] == 0
                and baseline['scope_closed_before_inspection'] is True,
                'Exact original closed-owner CURRENT baseline required')
            require(sha(baseline['diagnostic_gradients']['path']) == baseline['diagnostic_gradients']['sha256'],
                'Original CURRENT baseline gradient artifact changed')
            comparison = compare_gradients(baseline['diagnostic_gradients'], gradients, device)
            fields = ('losses', 'grad_norm', 'rounds', 'real_segments', 'parity', 'initial_state', 'prepared_buffers', 'selected_outputs')
            same = all(row[key] == baseline[key] for key in fields)
            gates = torch.tensor(int(same), device=device); dist.all_reduce(gates, op=dist.ReduceOp.MIN)
            row['comparison_before_clip'] = {**comparison, 'all6_original_objective_forward_packed_state_exact': bool(gates.item())}
            atomic_new_json(directory / f'preclip-rank{rank}.json', row)
            require(comparison['all_six_ranks_exact_equal'] and gates.item()
                and self.namespace['_OPTIMIZER_STEPS'] == 0, 'CURRENT raw mismatch preserved; candidateStep refused')
        else:
            atomic_new_json(directory / f'preclip-rank{rank}.json', row)
        self.gated = True

    def step(self, policy, optimizer):
        require(self.closed and self.gated and self.namespace['_OPTIMIZER_STEPS'] == 0,
            'Actual full CURRENT raw-gradient gate must precede sole guardedStep')
        self.require_ready_unchanged()
        return self._step(policy, optimizer)

    def close(self):
        try:
            if self.loop is not None: self.loop.close()
        finally:
            self.factory_stack.close()
        self.require_ready_unchanged()
        # Policy/saved tensors own provider views until this worker exits.
        # ROOT releases backing after all update/export/reload readers exit.
        # Separate original-factory fresh readers use no shared payload.


def controlled_request(args, manifest, selected):
    require(manifest['kind'] == 'native_CURRENT_shared_MLP_stream_controlled_cycle_v1'
        and manifest['production_admission'] is False and manifest['campaign_counter_mutations'] == 0
        and manifest['new_rollouts'] == 0 and manifest['comparison_tolerance'] is None
        and selected['maximum_full_segment_tokens'] <= 8767 and args.policy_version == 'native-p4'
        and args.next_policy_version == 'native-p5-controlled-proof' and args.learning_rate == 1e-5
        and args.resume is not None and args.resume_compatibility is None
        and args.controlled_arm in ('baseline', 'candidate'),
        'Only explicit bounded original P4/group5 controlled proof admitted')
    require(Path(manifest['admission_registry']).is_relative_to(Path(manifest['resource_request']['artifact_root'])),
        'Create-only per-experiment admission registry required')


def _cpu_ready(args, manifest, selected, *, persisted_compatibility):
    controlled_request(args, manifest, selected)
    import resum_grpo_training_native_value_v6 as original
    require(not original.torch.cuda.is_initialized(), 'CURRENT CPU admission must precede CUDA')
    require(all(sha(getattr(args, key)) == digest for key, digest in GROUP5_SHA.items()),
        'Exact immutable original group5 prepared/native/provenance bytes required')
    runtime = CurrentRuntime(args, manifest, original)
    ns = runtime.namespace
    # CPU validation deliberately uses the original factory, before shared setup.
    runtime._configure('qat_bf16_recomputed_policy_v25')
    ns['verify_preparation'](args.rollouts, args.provenance, args.base_sha256)
    ns['validate_rollouts'](args.rollouts, args.policy_version, args.base_sha256, 32768)
    native = ns['verify_native_values'](args.native_current_values)
    require(ns['_GROUP']['calls'] == 140 and ns['_GROUP']['actions'] == 48238
        and ns['_GROUP']['interval_count'] == 12, 'Every original group5 call/action/interval required')
    compatibility = original_compatibility(original, ns, args.resume, manifest.get('earned_original_CPU_gate'))
    if persisted_compatibility:
        require(checked(manifest['original_resume_compatibility']) == compatibility,
            'Persisted exact original V6 compatibility required in worker')
    state = original.verify_resume(args.resume, args.policy_version, native['policy_checkpoint'], args.base_sha256, sha(args.rollouts))
    return runtime, {'status': 'CPU_actual_CURRENT_source_state_preflight_only', 'runtime_contract': ns['runtime_contract'](args),
        'updates_before': state['updates_completed'], 'CUDA_initialized': False, 'qualification_claimed': False}, compatibility


def cpu_ready(args, manifest, selected):
    runtime, ready, _ = _cpu_ready(args, manifest, selected, persisted_compatibility=True)
    return runtime, ready


def parent_cpu_ready(args, manifest, selected, earned_original_gate=None):
    """No writes/provider: ROOT may publish returned exact compatibility after admission."""
    if earned_original_gate is not None:
        controlled_request(args, manifest, selected)
        import resum_grpo_training_native_value_v6 as original
        require(not original.torch.cuda.is_initialized(), 'CURRENT CPU admission must precede CUDA')
        gate = earned_gate(earned_original_gate)
        require(selected['maximum_full_segment_tokens'] <= 8767 and args.controlled_arm in ('baseline', 'candidate'),
            'Bounded controlled CURRENT arm required before deriving profile contract')
        for name, expected in gate['spec'].items():
            if name == 'output': continue  # Only additive output path may differ by arm.
            actual = getattr(args, name)
            if isinstance(actual, Path): actual = str(actual.resolve())
            require(actual == expected, 'ROOT-earned original specification changed: ' + name)
        runtime = CurrentRuntime(args, manifest, original)
        runtime._configure('qat_bf16_recomputed_policy_v25')
        compatibility = original_compatibility(original, runtime.namespace, args.resume, earned_original_gate)
        contract = {**gate['actual_original_CPU_ready']['runtime_contract'], **DELTA,
            'controlled_CURRENT_execution': execution_profile(args)}
        return {'status': 'CPU_actual_CURRENT_source_state_preflight_only', 'runtime_contract': contract,
            'updates_before': 4, 'CUDA_initialized': False, 'qualification_claimed': False,
            'earned_original_CPU_gate': earned_original_gate, 'original_resume_compatibility_payload': compatibility}
    _, ready, compatibility = _cpu_ready(args, manifest, selected, persisted_compatibility=False)
    return {**ready, 'original_resume_compatibility_payload': compatibility}


def run(args, selected):
    manifest = json.loads(args.runtime_manifest.read_text())
    runtime, ready = cpu_ready(args, manifest, selected)
    if args.preflight: return ready
    require(args.execute and not args.backward_only and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
        'ROOT soleStep execution and identical strict COMMON workspace required')
    ns, torch = runtime.namespace, runtime.namespace['torch']
    ns['require_execution_admission'](args)  # Original exact source/runtime/lease/cgroup checks BEFORE provider/CUDA.
    prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        return ns['update'](args)
    finally:
        try: runtime.close()
        finally: torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
