"""HELD BASE shared+MLP diagnostic; original COMMON math and exact state gates."""
import BASE_shared_host_cycle_common_v2 as _previous

globals().update({name: value for name, value in vars(_previous).items() if not name.startswith('__')})
for _name, _value in tuple(globals().items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_previous):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

IDENT = 'RESUMBASESHAREDMLP1'
ARM = 'shared_host_dense_prepared_lazy_MLP'
ARMS = (ARM,)
PROFILE = {**_previous.PROFILE, 'kind': 'isolated_BASE_shared_host_lazy_MLP_cache_v1',
    'candidate_storage_scope': 'one_owner_sealed_CPU_dense_prepared_and_lazy_one_layer_MLP_dense_GPU_cache',
    'input_VJP': 'original_full_BF16_matmul_reductionFalse_lazy_MLP_GPU_operand_reuse',
    'MLP_dense_cache_cap_bytes': 693633024, 'full32768_cached_capacity_qualified': False}
_READY = {}
MLP_CALLER_PACKET = {'path': str(LAB / 'reports/qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1_CPU_candidate.json'),
    'sha256': 'e646da18a33915aef874126788b263b7d61eb8e4ca913c1ae901dd4fc9f850bd'}
MLP_CALLER_REVIEW = {'path': str(LAB / 'reports/qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1_independent_source_review.json'),
    'sha256': '02dd9dd95d4c055895ef5815eab3eb0191a94cbcdee3f06be93d172a24b8a683'}
COMPONENT = LAB / 'experiments/MLPDENSECACHEACTUAL5090V1'
COMPONENT_HELPER_SHA = '527e48a632d63855fc2f021cea4a69e2d6648e15d3963e861195ed8e17b52ca2'


def mlp_runtime_gates(manifest):
    """Only actual published ROOT component closure and the exact caller peer pass."""
    caller = check_link(MLP_CALLER_PACKET)
    require(manifest['MLP_caller_source_review'] == MLP_CALLER_REVIEW, 'Exact actual new caller peer required')
    review = check_link(manifest['MLP_caller_source_review'])
    require(review['kind'] == 'qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet'] == MLP_CALLER_PACKET and review['source_sha256'] == caller['source_sha256']
        and all(manifest['source_sha256'].get(k) == v for k, v in caller['source_sha256'].items()),
        'Exact new MLP caller independent review required')
    terminal_spec, lease_spec = manifest['actual_MLP_component_terminal'], manifest['actual_MLP_component_lease_close']
    require(Path(terminal_spec['path']) == COMPONENT / 'root_actual_natural_terminal_component_v1.json'
        and Path(lease_spec['path']) == COMPONENT / 'root_actual_exact_lease_closed_v1.json'
        and all(isinstance(spec['sha256'], str) and len(spec['sha256']) == 64
            and set(spec['sha256']) <= set('0123456789abcdef') for spec in (terminal_spec, lease_spec)),
        'Only exact actual MLP component closure paths and published SHA256 allowed')
    terminal, lease = check_link(terminal_spec), check_link(lease_spec)
    require(terminal['kind'] == 'ROOT_actual_MLP_component_terminal_v1' and terminal['component'] == 'mlp'
        and terminal['classification'] == 'strict_component_pass' and terminal['strict_component_qualified'] is True
        and all(type(terminal[key]) is int and terminal[key] == 0
            for key in ('actual_exitcode', 'optimizer_steps', 'campaign_counter_mutations'))
        and terminal['whole_model_or_policy_qualified'] is False and terminal['half_elapsed_verified'] is False
        and terminal['helper_sha256'] == COMPONENT_HELPER_SHA
        and terminal['original_worker_epoch_gone'] is True and terminal['selected_GPU_apps_absent'] is True
        and terminal['actual_terminal']['state'] == 'inactive' and terminal['actual_terminal']['main_pid'] == 0
        and terminal['actual_systemd_outcome'] == {'Result': 'success', 'ExecMainStatus': '0'},
        'Published original owned strict MLP component success required; CPU scope cannot qualify it')
    require(lease['kind'] == 'ROOT_actual_MLP_component_lease_closed_v1'
        and lease['original_owner'] == terminal['original_owner'] and lease['terminal'] == terminal_spec
        and lease['campaign_counter_mutations'] == lease['service_actions'] == 0
        and lease['ended_lease']['ended'] is True and lease['ended_lease']['state_at_launch'] == 'ended'
        and lease['ended_lease']['id'] == COMPONENT.name
        and lease['ended_lease']['unit'] == terminal['original_owner']['unit']
        and lease['ended_lease']['main_pid_at_launch'] == str(terminal['original_owner']['main_pid'])
        and lease['ended_lease']['terminal_proof'] == terminal_spec['path']
        and lease['ended_lease']['terminal_proof_sha256'] == terminal_spec['sha256'],
        'Exact original MLP component lease closure required')
    report = check_link(terminal['actual_report'])
    require(Path(terminal['actual_report']['path']) == COMPONENT / 'rank_0_result.json'
        and report['status'] == 'strict_component_pass' and report['strict_component_pass'] is True
        and report['optimizer_steps'] == 0 and report['whole_model_or_policy_qualified'] is False
        and set(report['checks']) == {'candidate', 'baseline_after'}
        and all(set(pair) == {'forward', 'input_gradient'} and all(test['exact_equal'] is True
            and test['raw_bytes_exact'] is True for test in pair.values()) for pair in report['checks'].values()),
        'Original strict FW/inputVJP B/candidate/B result required')


_source_review_gate = source_review_gate


def source_review_gate(manifest):
    _source_review_gate(manifest)
    mlp_runtime_gates(manifest)


_preflight_tree = ast.parse(inspect.getsource(_previous._previous_common.preflight))
_replacements = {'experiments/RESUMBASESHARED1': 'experiments/' + IDENT,
    'RESUMBASESHARED1': IDENT, 'grpo-lab-resumbaseshared1.service': 'grpo-lab-' + IDENT.lower() + '.service'}
_changes = {key: 0 for key in _replacements}
for _node in ast.walk(_preflight_tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str) and _node.value in _replacements:
        _changes[_node.value] += 1
        _node.value = _replacements[_node.value]
require(all(value == 1 for value in _changes.values()), 'Only three original common identity literals may change')
_preflight_tree.body[0].name = '_preflight'
exec(compile(ast.fix_missing_locations(_preflight_tree), __file__, 'exec'), globals())


def preflight(path):
    result = _preflight(path)
    for name in ('BASE_shared_host_cycle_common_v2.py', 'BASE_shared_host_cycle_worker_v2.py',
            'BASE_shared_host_MLP_cycle_common_v1.py', 'BASE_shared_host_MLP_cycle_worker_v1.py',
            'qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1.py'):
        controls.pinned(LAB / 'adapters' / name, result[0]['source_sha256'])
    return result


_owned_start = FunctionType(_previous._owned_start.__code__,
    {**_previous._owned_start.__globals__, 'preflight': preflight,
        'coordinator_owner_gate': coordinator_owner_gate},
    argdefs=_previous._owned_start.__defaults__, closure=_previous._owned_start.__closure__)
