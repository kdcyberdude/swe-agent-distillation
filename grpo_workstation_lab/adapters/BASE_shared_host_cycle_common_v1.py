"""Isolated shared-host BASE cycle admission and original ownership/state helpers."""
from BASE_cache_matched_cycle_common_v1 import *
import BASE_cache_matched_cycle_common_v1 as original
import BASE_shared_host_backward_comparison_v1 as shared_backward

sys.path.insert(0, str(LAB / 'orchestration'))
import BASE_reuse_actual_closed_baseline_v1 as historical

ARM = 'shared_host_dense_prepared'
ARMS = (ARM,)
KIND = 'BASE_shared_host_cycle_parent_v1'
STATE_KIND = 'BASE_shared_host_cycle_diagnostic_state_v1'
PROFILE = {'kind': 'isolated_BASE_one_owner_shared_frozen_dense_prepared_v1',
    'objective_LoRA_initializer_step_export_restore': 'unchanged_effective_V4_factory25_seed7',
    'attention_backend': 'gemma_tiled_efficient_training_v8',
    'attention_kernel': 'COMMON_forced_EFFICIENT_ATTENTION',
    'deterministic_algorithms': True, 'deterministic_warn_only': False,
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'learning_rate': 1e-5,
    'dense_shared_bytes': 58573455360, 'prepared_shared_bytes': 16535715840,
    'baseline_CPU_limit_bytes': 306561024,
    'candidate_storage_scope': 'one_owner_sealed_readonly_CPU_dense_and_prepared_with_original_one_current_layer_GPU_cache',
    'input_VJP': 'original_full_BF16_operand_matmul_reduced_precision_false_per_VJP_GPU_stage',
    'shared_backing_released_before_step': False, 'private_whole_CPU_cache': False,
    'production_admission': False}
_READY = {}


def check_link(spec):
    return checked(spec['path'], spec['sha256'])


def source_review_gate(manifest):
    spec = manifest['diagnostic_source_packet']
    packet = checked(spec['path'], spec['sha256'])
    peer = check_link(manifest['diagnostic_source_review'])
    require(packet['kind'] == 'BASE_shared_host_cycle_v1_CPU_candidate'
        and packet['CUDA_initialized'] is False
        and peer['kind'] == 'BASE_shared_host_cycle_v1_independent_source_review'
        and peer['status'] == 'pass_CPU_source_scope_only' and peer['independent_review'] is True
        and peer['reviewed_packet'] == spec and peer['source_sha256'] == packet['source_sha256']
        and all(manifest['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Exact independent shared-cycle source packet required before CUDA')


def historical_access(manifest):
    spec = manifest['historical_baseline_access']
    access = checked(spec['path'], spec['sha256'])
    require(access['kind'] == 'historical_closed_BASE_baseline_access_v1'
        and access['historical_only'] is True and access['matched_pair_pass'] is False
        and access['original_pair_failure_preserved'] is True and access['production_admission'] is False
        and access['baseline_peak_is_fresh_candidate_capacity'] is False
        and access['manifest'] == checked(historical.ARTIFACT / 'manifest.json', historical.FIXED['manifest.json'])
        and access['owner'] == checked(historical.ARTIFACT / 'parent_owned_v1.json', historical.FIXED['parent_owned_v1.json'])
        and access['saved_baseline_owner_live_peak_bytes'] == historical.BASELINE_PEAK,
        'Original closed failed-pair baseline remains historical only')
    return access


def historical_record(manifest, phase, rank):
    return historical.historical_phase_record(historical_access(manifest), phase, rank)


def preflight(path):
    path = Path(path).resolve(); manifest = controls.read_json(path)
    artifact = LAB / 'experiments/RESUMBASESHARED1'
    require(path == artifact / 'manifest.json' and manifest['id'] == 'RESUMBASESHARED1'
        and manifest['kind'] == KIND and manifest['unit'] == 'grpo-lab-resumbaseshared1.service'
        and Path(manifest['resource_request']['artifact_root']) == artifact
        and manifest['root_restore_evaluation_authorized'] is True
        and manifest['diagnostic_runtime_profile'] == PROFILE and manifest['comparison_branches'] == list(ARMS)
        and manifest['diagnostic_optimizer_steps_per_arm'] == 1
        and all(manifest[name] is False for name in ('optimizer_admission', 'production_admission',
            'input_consumption', 'candidate_checkpoint_consumption', 'real_training_registry_mutation',
            'real_campaign_iteration_counter_mutation', 'partial_workload'))
        and manifest['comparison_tolerance'] is None and manifest['selected_original_calls'] == 144
        and manifest['shared_native_prepared_GPU_builder_authorized'] is True,
        'One isolated full144 original-V8 shared-host cycle required')
    pins = manifest['source_sha256']
    for relative in pins: controls.pinned(ROOT / relative, pins)
    for name in ('BASE_shared_host_cycle_common_v1.py', 'BASE_shared_host_cycle_worker_v1.py'):
        controls.pinned(LAB / 'adapters' / name, pins)
    source_review_gate(manifest)
    packet = checked(original.FULL_PACKET, original.FULL_SHA)
    require(all(pins.get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Original full144 source/math prerequisites must remain immutable')
    access = historical_access(manifest)
    gate = frozen.control_gate.verify(manifest['resolved_control_verdict'])
    require(manifest['branch_backend'] == gate['branch_backend'] == {
        'control_deterministic_algorithms': True, 'control_deterministic_warn_only': False,
        'attention_backend': 'unchanged_forced_EFFICIENT_ATTENTION'}, 'Actual earned COMMON strict backend required')
    require(all(pins.get(name) == digest for name, digest in gate['source_and_evidence_sha256'].items()),
        'Earned COMMON actual evidence must remain pinned')
    frozen.cycle_gate.first_cycle_gate(manifest['first_cycle_receipt'])
    frozen.native.checkpoint_gate(manifest['current_model_identity'])
    request = manifest['resource_request']
    require(request['host_ram_peak_gib_estimate'] == 160 and request['host_ram_reserve_gib'] == 32
        and request['docker_slots'] == 0 and request['cpu_threads'] == 24
        and request['ports'] == [29806, 29807] and request['timeout_seconds'] == 10800
        and request['disk_output_quota_gib'] == 8
        and manifest['shared_backing_ready_path'] == str(artifact / 'shared_backing_ready_v1.json'),
        'Exact owned160GiB plus32GiB reserve and generated READY path required')
    check_link(manifest['shared_backing_plan'])
    group = LAB / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
    paths = [controls.pinned(manifest[name], pins) for name in
        ('benchmark_prepared_rollouts', 'benchmark_provenance', 'benchmark_native_current_values')]
    require(paths == [group / 'prepared_rollouts.json', group / 'preparation_proof.json',
        group / 'native_current_head_values_v1/native_current_values.json'], 'Exact saved BASE group1 inputs required')
    require(all(pins[str(path.relative_to(ROOT))] == access['manifest']['source_sha256'][str(path.relative_to(ROOT))]
        for path in paths), 'Captured full144 inputs must retain the original observed baseline SHA')
    inputs = original.benchmark.prepare(*paths)
    bounds = benchmark.storage.workload_bounds(inputs)
    require(inputs['plan']['original_calls'] == 144 and bounds['maximum_combined_tokens'] == 8767
        and bounds['maximum_action_tokens'] == 2032, 'Full144 original8767/2032 geometry required')
    inputs.update(control_deterministic_algorithms=True,
        cache_resource_bounds={'peak_budget_bytes': 160 * 2**30, 'host_reserve_bytes': 32 * 2**30},
        cache_owner_expectation={'unit': manifest['unit'], 'artifact_root': request['artifact_root']},
        _historical_access=access)
    return manifest, {'runtime_contract': {'learning_rate': 1e-5}}, inputs


def coordinator_owner_gate(manifest, owner):
    command = manifest['command']; entry = command.index('/usr/bin/python3')
    require(command[entry:] == manifest['coordinator_command'], 'Exact new coordinator MainPID argv required')
    source_review_gate(manifest)
    return FunctionType(original._coordinator_owner.__code__, {**original._owner_globals,
        'UNIT': manifest['unit'], 'RUN_ID': manifest['id']})(manifest, owner)


_owned_start = FunctionType(original.owned_start.__code__,
    {**original.owned_start.__globals__, 'preflight': preflight,
        'coordinator_owner_gate': coordinator_owner_gate},
    argdefs=original.owned_start.__defaults__, closure=original.owned_start.__closure__)


def ready_gate(manifest, owner):
    path = Path(manifest['shared_backing_ready_path']); deadline = time.monotonic() + 180
    while not path.exists() and time.monotonic() < deadline: time.sleep(.1)
    spec = {'path': str(path), 'sha256': controls.digest(path)}
    ready = check_link(spec)
    require(ready['kind'] == 'shared_frozen_native_backing_READY_v1'
        and ready['source_sha256'] == manifest['source_sha256'] and ready['owner'] == owner
        and ready['plan'] == manifest['shared_backing_plan']
        and ready['all_four_seals'] is True
        and set(ready['fd_links']) == {'dense', 'packed'}
        and set(ready['build_receipts']) == {'dense', 'packed'}, 'Actual source/owner-bound sealed READY required')
    artifact = Path(manifest['resource_request']['artifact_root'])
    for region, link in ready['build_receipts'].items():
        receipt = check_link(link)
        require(link['path'] == str(artifact / f'shared_{region}_build_v1.json')
            and receipt['kind'] == f'shared_frozen_native_{region}_build_v1'
            and receipt['source_sha256'] == manifest['source_sha256'] and receipt['owner'] == owner
            and receipt['plan'] == manifest['shared_backing_plan'] and bool(receipt['raw_hashes']),
            'Actual source/owner/plan builder receipt required')
        creator = receipt['creator']
        require(creator['control_group'] == owner['control_group']
            and creator['invocation_id'] == owner['invocation_id'], 'Builder must remain in actual owning job')
        if region == 'dense':
            require(creator['pid'] == owner['main_pid'] and creator['start_ticks'] == owner['main_start_ticks']
                and creator['cmdline'] == owner['cmdline'], 'Dense creator must be actual owner')
        else:
            builder = check_link(receipt['builder'])
            require(receipt['GPUauthorization'] is True
                and receipt['builder']['path'] == str(artifact / 'shared_gpu_builder_owned_v1.json')
                and creator == {key: builder[key] for key in ('pid', 'start_ticks', 'cmdline', 'invocation_id', 'control_group')}
                and builder['manifest_sha256'] == controls.digest(artifact / 'manifest.json')
                and builder['cmdline'] == manifest['shared_gpu_builder_command'],
                'Actual source0 authorized builder required')
    return spec, ready


def finish_owned_start(path, result):
    manifest, metadata, inputs, artifact, rank, identity = result
    owner = controls.read_json(artifact / 'parent_owned_v1.json')
    spec, ready = ready_gate(manifest, owner)
    _READY[str(Path(path).resolve())] = (spec, ready)
    inputs['_shared_backing_ready'] = spec
    return manifest, metadata, inputs, artifact, rank, identity


def owned_start(path):
    return finish_owned_start(path, _owned_start(path))


def immutable_inputs(manifest):
    result = frozen.immutable_inputs(manifest)
    for spec in (manifest['historical_baseline_access'], manifest['shared_backing_plan']):
        result[spec['path']] = controls.digest(spec['path'])
        require(result[spec['path']] == spec['sha256'], 'Immutable historical/plan link changed')
    key = str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')
    spec, _ = _READY[key]
    require(controls.digest(spec['path']) == spec['sha256'], 'Actual generated READY bytes changed')
    result[spec['path']] = spec['sha256']
    return result


def evidence(path, manifest, rank, identity, arm, phase):
    row = FunctionType(original.evidence.__code__, globals())(path, manifest, rank, identity, arm, phase)
    return {**row, 'actual_shared_backing_READY': _READY[str(Path(path).resolve())][0],
        'historical_baseline_access': manifest['historical_baseline_access']}


phase_record = FunctionType(original.phase_record.__code__, globals())
rng_summary = original.rng_summary
diagnostic_metadata = FunctionType(original.diagnostic_metadata.__code__, globals())
validate_diagnostic_export = FunctionType(original.validate_diagnostic_export.__code__, globals())

# Internal comparison roles retain original actual row identities. Only the
# candidate attention requirement changes to the original V8 backend; no old
# baseline row is rewritten or advertised as a new owner/phase.
_pair_tree = ast.parse(inspect.getsource(historical.cycle.compare_completed))
_pair_tree.body[0].name = '_original_pair_compare'
_attention_changes = 0
for node in ast.walk(_pair_tree):
    if isinstance(node, ast.Constant) and node.value == 'gemma_short_local_head8_attention_v1':
        node.value = PROFILE['attention_backend']; _attention_changes += 1
require(_attention_changes == 1, 'Only original pair candidate attention requirement may change')
exec(compile(ast.fix_missing_locations(_pair_tree), __file__, 'exec'),
    {**historical.cycle.compare_completed.__globals__}, _pair_functions := {})
_original_pair_compare = _pair_functions['_original_pair_compare']


def compare_completed(baseline, candidate):
    require(baseline['kind'] == 'historical_closed_BASE_baseline_access_v1'
        and baseline['historical_only'] is True and baseline['matched_pair_pass'] is False,
        'Actual independently closed historical baseline required')
    return _original_pair_compare({'baseline': baseline,
        'whole_cpu_cache_short_local_head8': candidate})
