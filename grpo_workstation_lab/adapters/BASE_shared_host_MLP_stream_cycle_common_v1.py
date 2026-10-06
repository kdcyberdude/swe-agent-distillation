"""Shared+MLP+stream diagnostic; closed actual component proofs before CUDA."""
import copy
import importlib
import BASE_shared_host_MLP_cycle_common_v1 as _stream_common_source

globals().update({name: value for name, value in vars(_stream_common_source).items() if not name.startswith('__')})
for _name, _value in tuple(globals().items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_stream_common_source):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound

IDENT = 'RESUMBASESHAREDMLPSTREAM1'
ARM = 'shared_host_dense_prepared_lazy_MLP_four_stable_streams'
ARMS = (ARM,)
PROFILE = {**_stream_common_source.PROFILE, 'kind': 'isolated_BASE_shared_host_MLP_four_stable_streams_v1',
    'candidate_attention_backend': 'gemma_V8_four_stable_streams_component_v1',
    'attention_execution': 'four_stable_streams_complete_original_head4_calls_ordered_CPU_drains',
    'eligible_maximum_sequence_length': 8767, 'long_or_unsupported_attention': 'original_V8_before_side_stream_tensor_work',
    'actual_component_proofs_required': ['global8767', 'local8767'],
    'stream_scope': 'once_per_full_rank_backward_fenced_and_cleared_before_unclipped_gradient_inspection',
    'full32768_cached_capacity_qualified': False, 'current_nonzero_policy_qualified': False}
_READY = {}
STREAM_COMPONENTS = {
    'global8767': {'id': 'V8GLOBAL8767FOURSTREAM5090V2',
        'helper': 'root_close_actual_V8_global8767_four_stream_v2',
        'helper_sha256': '9145248c90ea540e9d348eb947e9f6db95bde39da2d32c15b8e69a9a850aa435',
        'terminal': {'path': str(LAB / 'experiments/V8GLOBAL8767FOURSTREAM5090V2/root_actual_natural_terminal_component_v1.json'),
            'sha256': '908f50d2a80d49be9e7cd9c0f1d70dccfa127385cb707f1db4571d94c23d3236'},
        'lease_close': {'path': str(LAB / 'experiments/V8GLOBAL8767FOURSTREAM5090V2/root_actual_exact_lease_closed_v1.json'),
            'sha256': 'a3db0d86617a0fad4a9beec6f3d9d05a97ee436a2aa5878c562bbcca3c0631b3'}},
    'local8767': {'id': 'V8LOCAL8767FOURSTREAM5090V2',
        'helper': 'root_close_actual_V8_local8767_four_stream_v2',
        'helper_sha256': 'd7c0a47fa8cdf7e4248e42f7c0bff7d670c425ed07bc230cd5b60189390fd13e',
        'terminal': {'path': str(LAB / 'experiments/V8LOCAL8767FOURSTREAM5090V2/root_actual_natural_terminal_component_v1.json'),
            'sha256': 'd3d3dcf0751c97cbda6fa90fd0e32d3d81e306cdc29b5047bada93d42acfe941'},
        'lease_close': {'path': str(LAB / 'experiments/V8LOCAL8767FOURSTREAM5090V2/root_actual_exact_lease_closed_v1.json'),
            'sha256': '8c017e6bf6c31bfe367a5e93f0261b212ae1e166a1a0b8b7274f6982e7b0813d'}}}


def stream_runtime_gates(manifest):
    require(manifest.get('actual_attention_stream_components') == STREAM_COMPONENTS,
        'Both exact actual global/local closed stream components required')
    pins = {}; components = {}
    for name, proof in STREAM_COMPONENTS.items():
        helper_path = LAB / 'orchestration' / (proof['helper'] + '.py')
        require(controls.digest(helper_path) == proof['helper_sha256'], 'Exact component closure reader source required')
        helper = importlib.import_module(proof['helper'])
        terminal, lease = check_link(proof['terminal']), check_link(proof['lease_close'])
        require(terminal['helper_sha256'] == proof['helper_sha256'] and terminal['component'] == 'four_stream'
            and terminal['classification'] == 'strict_component_pass' and terminal['strict_component_qualified'] is True
            and terminal['original_worker_epoch_gone'] is True and terminal['selected_GPU_apps_absent'] is True
            and terminal['actual_exitcode'] == terminal['optimizer_steps'] == terminal['campaign_counter_mutations'] == 0
            and terminal['whole_model_or_policy_qualified'] is False
            and terminal['actual_terminal']['state'] == 'inactive' and terminal['actual_terminal']['main_pid'] == 0,
            'Actual ROOT strict component success/closed owner required; CPU results cannot admit execution')
        owner = terminal['original_owner']; expected_owner = tuple(owner[key] for key in
            ('main_pid', 'main_start_ticks', 'invocation_id'))
        reader = FunctionType(helper.immutable_inputs.__code__,
            {**helper.immutable_inputs.__globals__, 'EXPECTED_OWNER': expected_owner})
        out, component_manifest, actual_owner = reader('four_stream')
        require(out == LAB / 'experiments' / proof['id'] and owner == actual_owner, 'Exact original component owner/source required')
        report = check_link(terminal['actual_report']); started = check_link(terminal['started'])
        manifest_sha = controls.digest(out / 'manifest.json')
        classified = helper.classify('four_stream', terminal['actual_systemd_outcome'], started, report,
            component_manifest, owner, manifest_sha)
        require(classified['strict_component_qualified'] is True, 'Full FW/dQ/dK/dV actual byte and memory gate required')
        scope_link = {'path': str(out / 'four_stream_scope_closed_v1.json'),
            'sha256': controls.digest(out / 'four_stream_scope_closed_v1.json')}
        helper.require_scope_closed(check_link(scope_link), report, component_manifest, owner, manifest_sha)
        raw = [run['raw_tensors'] for run in report['runs'].values()] + [scope_link]
        require(sorted(raw, key=lambda row: row['path']) == sorted(terminal['raw_outputs_rehashed'], key=lambda row: row['path']),
            'ROOT-rehashed exact B/C/B outputs and closed-scope receipt must match saved component report')
        ended = lease['ended_lease']
        require(lease['original_owner'] == owner and lease['terminal'] == proof['terminal']
            and ended['ended'] is True and ended['state_at_launch'] == 'ended' and ended['id'] == proof['id']
            and ended['unit'] == owner['unit'] and ended['main_pid_at_launch'] == str(owner['main_pid'])
            and ended['terminal_proof'] == proof['terminal']['path']
            and ended['terminal_proof_sha256'] == proof['terminal']['sha256']
            and lease['campaign_counter_mutations'] == lease['service_actions'] == 0,
            'Exact single actual component lease must be ended')
        for relative, digest in component_manifest['source_sha256'].items():
            require(controls.digest(ROOT / relative) == digest, 'Actual component source changed')
            require(relative not in pins or pins[relative] == digest, 'Component source pins conflict')
            pins[relative] = digest
        for spec in (proof['terminal'], proof['lease_close'], terminal['actual_report'], terminal['started'], scope_link):
            pins[str(Path(spec['path']).relative_to(ROOT))] = spec['sha256']
        for path in (helper_path, out / 'manifest.json', out / 'parent_owned_v1.json', out / 'parent_admission_v1.json'):
            pins[str(path.relative_to(ROOT))] = controls.digest(path)
        components[name] = {'terminal': proof['terminal'], 'lease_close': proof['lease_close'],
            'exact_FW_dQ_dK_dV_component_only': True, 'whole_model_qualified': False}
    if 'source_sha256' in manifest:
        require(all(manifest['source_sha256'].get(name) == digest for name, digest in pins.items()),
            'All actual component source/owner/closure proofs must be pinned before CUDA')
    return {'both_actual_components_qualified': True, 'components': components, 'source_sha256': pins,
        'maximum_component_length': 8767, 'whole_model_qualified': False}


_MLP_source_review_gate = source_review_gate
def source_review_gate(manifest):
    _MLP_source_review_gate(manifest)
    stream_runtime_gates(manifest)


_tree = copy.deepcopy(_stream_common_source._preflight_tree)
_changes = {'namespace': 0, 'ports': 0}
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str):
        if 'RESUMBASESHAREDMLP1' in _node.value or 'resumbasesharedmlp1' in _node.value:
            _node.value = _node.value.replace('RESUMBASESHAREDMLP1', IDENT).replace('resumbasesharedmlp1', IDENT.lower())
            _changes['namespace'] += 1
    elif isinstance(_node, ast.List) and ast.unparse(_node) == '[29806, 29807]':
        _node.elts = [ast.Constant(29823), ast.Constant(29824)]; _changes['ports'] += 1
require(_changes == {'namespace': 3, 'ports': 1}, 'Only exact new namespace/ports may change')
_tree.body[0].name = '_stream_preflight'
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

def preflight(path):
    result = _stream_preflight(path)
    for name in ('BASE_shared_host_MLP_stream_attention_caller_v1.py', 'BASE_shared_host_MLP_stream_cycle_common_v1.py',
            'BASE_shared_host_MLP_stream_cycle_worker_v1.py', 'gemma_V8_four_stable_streams_component_v1.py'):
        controls.pinned(LAB / 'adapters' / name, result[0]['source_sha256'])
    return result

_owned_start = FunctionType(_stream_common_source._owned_start.__code__,
    {**_stream_common_source._owned_start.__globals__, 'preflight': preflight, 'coordinator_owner_gate': coordinator_owner_gate},
    argdefs=_stream_common_source._owned_start.__defaults__, closure=_stream_common_source._owned_start.__closure__)
