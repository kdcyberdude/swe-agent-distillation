"""ROOT-only exact-epoch profiler closure; default read-free CPU dry."""
import ast
import inspect
import math
import root_close_actual_attention_graph_component_v1 as graph

previous = graph.previous
argparse, json, Path = previous.argparse, previous.json, previous.Path
LAB, ROOT, owned = previous.LAB, previous.ROOT, previous.owned
require, load, link = previous.require, previous.load, previous.link
GPU5_UUID = previous.GPU5_UUID
IDENT = 'V8GLOBAL8767PROFILE5090V1'
PACKET_SHA = '7bae7907f69c00ed040b65615cb40afdc115283e6139124533d882baa0907e26'
ROOT_CHECK_SHA = 'c6490341cc20fd27937df5d6e294472923478d5586b76feb76361be0b4c86595'
TRACE_CAP, SUMMARY_CAP = 64 * 2**20, 8 * 2**20
ORDER, LABELS = set(previous.ORDER), {'forward', 'dQ', 'dK', 'dV'}
EXPECTED_OWNER = None
bound, end_exact_lease = graph.bound, previous.end_exact_lease


def immutable_inputs(component):
    require(component == 'profile' and EXPECTED_OWNER is not None, 'Explicit exact ROOT owner tuple required')
    out = LAB / 'experiments' / IDENT
    packet_path = LAB / 'reports/V8_global8767_profile_v1_CPU_candidate.json'
    config_path = LAB / 'configs/V8_global8767_profile_component_v1.json'
    check_path = LAB / 'reports/V8_global8767_profile_v1_ROOT_source_check.json'
    require(owned.sha(packet_path) == PACKET_SHA and owned.sha(check_path) == ROOT_CHECK_SHA,
        'Exact immutable profiler packet/ROOT source check required')
    packet, check = load(packet_path), load(check_path)
    require(owned.sha(config_path) == packet['config_sha256']
        and check['root_source_second_look'] is True and check['status'] == 'pass_CPU_source_scope_only'
        and check['source_sha256'] == packet['source_sha256']
        and check['reviewed_packet'] == {'path': str(packet_path), 'sha256': PACKET_SHA}, 'Exact profiler source boundary required')
    expected = load(config_path)
    expected['source_sha256'].update({str(path.relative_to(ROOT)): owned.sha(path) for path in (packet_path, config_path)})
    manifest, owner = load(out / 'manifest.json'), load(out / 'parent_owned_v1.json')
    require(manifest == expected and manifest['id'] == IDENT
        and manifest['resource_request']['gpu_uuids'] == [GPU5_UUID], 'Exact profiler manifest/source/GPU5 namespace required')
    start = manifest['command'].index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    allowed = [manifest['command'][start:], [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['command'][start:]]]
    require((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) == EXPECTED_OWNER
        and owner['unit'] == manifest['unit'] and owner['allowed_cmdlines'] == allowed and owner['cmdline'] in allowed
        and owner['unit'] in Path(owner['control_group']).parts, 'Exact literal owner epoch and original command required')
    admission = load(out / 'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == owned.sha(out / 'manifest.json')
        and admission['CPU_candidate_sha256'] == PACKET_SHA and admission['optimizer_steps'] == 0,
        'Exact original source-bound profiler admission required')
    return out, manifest, owner


def classify(component, properties, started, report, manifest, owner, manifest_sha):
    require(component == 'profile', 'Only the prescribed profiler namespace')
    bound(started, started, manifest, owner, manifest_sha)
    require(set(properties) == {'Result', 'ExecMainStatus'} and properties['ExecMainStatus'].isdigit(), 'Actual terminal outcome required')
    if properties != {'Result': 'success', 'ExecMainStatus': '0'}:
        if report is not None: bound(report, started, manifest, owner, manifest_sha)
        return {'classification': 'runtime_failure', 'strict_component_qualified': False, 'actual_exitcode': int(properties['ExecMainStatus'])}
    require(report is not None, 'Natural success requires an actual completed result')
    bound(report, started, manifest, owner, manifest_sha)
    profile = report['untimed_original_profile']
    require(set(report['runs']) == ORDER and set(report['checks']) == {'candidate', 'baseline_after'}
        and all(set(pair) == LABELS for pair in report['checks'].values())
        and set(profile['checks_against_baseline_after']) == LABELS, 'Original full B/C/B and all profiled VJP checks required')
    profile_pass = all(test['exact_equal'] and test['raw_bytes_exact'] for test in profile['checks_against_baseline_after'].values())
    readout, traffic = report['runs']['candidate']['readout'], report['KV_transfer_model']
    flags = [test['exact_equal'] and test['raw_bytes_exact'] for pair in report['checks'].values() for test in pair.values()]
    passed = all(flags) and profile_pass and readout['mode'] == 'kv_block_accumulation' and readout['kv_flushes'] == 8 \
        and readout['kv_flush_bytes'] == traffic['candidate_expected_KV_D2H_bytes'] \
        and readout['accumulator_bytes'] == traffic['largest_accumulator_bytes']
    require(type(profile['strict_bytes_pass']) is bool and profile['strict_bytes_pass'] == profile_pass
        and type(report['strict_component_pass']) is bool and report['strict_component_pass'] == passed
        and report['status'] == ('strict_component_pass' if passed else 'strict_component_failed'), 'Actual strict-byte result inconsistent')
    require(profile['original_baseline_replays'] == 1 and profile['timing_excluded_from_BCB'] is True
        and profile['input_sha256'] == report['input_sha256']
        and profile['whole_model_or_policy_qualified'] is False and profile['full_cycle_speed_qualified'] is False
        and report['whole_model_or_policy_qualified'] is False and report['end_to_end_50_percent_less_elapsed_verified'] is False,
        'Untimed original replay and component-only scope required')
    for run in report['runs'].values():
        timing = run['timing']
        require(all(math.isfinite(timing[key]) and timing[key] >= 0 for key in ('forward_wall_seconds', 'backward_wall_seconds',
            'forward_CUDA_event_ms', 'backward_CUDA_event_ms'))
            and 0 <= timing['peak_allocated_bytes'] <= timing['peak_reserved_bytes'] <= 4 * 2**30, 'Original timing/GPU4GiB bounds required')
    memories = [run['actual_owned_memory'] for run in report['runs'].values()] + [report['actual_owned_memory']] \
        + [profile[key] for key in ('actual_owned_memory_before', 'actual_owned_memory_after_replay', 'actual_owned_memory_after_export')]
    for memory in memories:
        require(memory['cgroup'] == str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
            and memory['max_bytes'] == 8 * 2**30 and 0 <= memory['current_bytes'] <= memory['peak_bytes'] <= 8 * 2**30,
            'Saved owner-live whole8GiB memory required; no retired peak inference')
    require(0 <= report['actual_peak_including_result_inspection_bytes'] <= 4 * 2**30
        and profile['artifact_bytes_at_profile_export'] <= 2 * 2**30, 'Original result GPU/artifact bounds required')
    return {'classification': 'strict_component_pass' if passed else 'strict_byte_failure',
        'strict_component_qualified': passed, 'actual_exitcode': 0}


def completed_links(out, report):
    rows = []
    for phase, run in report['runs'].items():
        require(run['raw_tensors'] == link(out / (phase + '.safetensors')), 'Original full B/C/B raw bytes changed')
        rows.append(run['raw_tensors'])
    profile = report['untimed_original_profile']
    for key, name, cap in (('trace', 'original_V8_untimed_trace.json', TRACE_CAP),
            ('operator_summary', 'original_V8_untimed_operator_summary.json', SUMMARY_CAP)):
        path = out / name
        require(profile[key] == {**link(path), 'bytes': path.stat().st_size} and path.stat().st_size <= cap,
            'Actual saved profiler artifact/cap changed')
    summary = load(out / 'original_V8_untimed_operator_summary.json')
    require(summary['kind'] == 'original_V8_8767_untimed_operator_summary_v1'
        and summary['activities'] == ['CPU', 'CUDA'] and summary['record_shapes'] is False
        and summary['tensor_input_shapes_captured'] is False and summary['timing_excluded_from_BCB'] is True
        and summary['chrome_event_counts']['kernel'] > 0, 'Actual CUDA trace, no shape retention and untimed summary required')
    require(sum(path.stat().st_size for path in out.rglob('*') if path.is_file()) <= 2 * 2**30,
        'Actual original2GiB artifact bound exceeded')
    return rows


def profile_links(out):
    return {name: {**link(out / name), 'bytes': (out / name).stat().st_size, 'cap_bytes': cap,
        'cap_passed': (out / name).stat().st_size <= cap} for name, cap in (
            ('original_V8_untimed_trace.json', TRACE_CAP), ('original_V8_untimed_operator_summary.json', SUMMARY_CAP))
        if (out / name).exists()}


# Exact original terminal, worker epoch, selected-GPU absence and lease code.
_tree = ast.parse(inspect.getsource(previous.close)); _body = _tree.body[0].body
_index = next(i for i, node in enumerate(_body) if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == 'raw_links' for target in node.targets))
require(isinstance(_body[_index + 1], ast.If), 'Original completed raw boundary changed')
_body[_index:_index + 2] = ast.parse('raw_links = completed_links(out, report) if result_path.exists() else []').body
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str):
        _node.value = _node.value.replace('ROOT_actual_MLP_component_', 'ROOT_actual_V8_global8767_profile_component_')
    if isinstance(_node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == 'raw_outputs_rehashed' for key in _node.keys):
        _node.keys.append(ast.Constant('profile_artifacts')); _node.values.append(ast.parse('profile_links(out)', mode='eval').body)
_scope = {**previous.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
close = _scope['close']


def main():
    global EXPECTED_OWNER
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-main', type=int); parser.add_argument('--expected-start', type=int)
    parser.add_argument('--expected-invocation'); args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': IDENT, 'packet_sha256': PACKET_SHA,
            'ROOT_source_check_sha256': ROOT_CHECK_SHA, 'literal_actual_owner_pending': True, 'service_actions': 0})); return
    require(args.expected_main is not None and args.expected_main > 1 and args.expected_start is not None
        and args.expected_start > 0 and args.expected_invocation is not None and len(args.expected_invocation) == 32
        and all(value in '0123456789abcdef' for value in args.expected_invocation), 'Exact actual owner arguments required')
    EXPECTED_OWNER = (args.expected_main, args.expected_start, args.expected_invocation)
    close('profile')


if __name__ == '__main__': main()
