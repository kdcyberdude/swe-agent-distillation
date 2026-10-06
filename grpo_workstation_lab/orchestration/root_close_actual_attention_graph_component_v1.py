"""ROOT-only fixed graph component natural closure; default read-free CPU dry."""
import ast
import inspect
import math
import root_close_actual_MLP_components_v1 as previous

argparse, json, Path = previous.argparse, previous.json, previous.Path
LAB, ROOT, owned = previous.LAB, previous.ROOT, previous.owned
require, load, link = previous.require, previous.load, previous.link
GPU5_UUID = previous.GPU5_UUID
IDENT = 'ATTENTIONINNERGRAPH5090V1'
PACKET_SHA = '91461b6c4551bc29540cf779dc289411cb41a00ada49cbadfd89e17b5c3649ae'
LABELS = {'forward', 'dQ', 'dK', 'dV'}
ORDER = {'baseline_before', 'graph', 'baseline_after'}
PAIRS = {'graph', 'baseline_after', 'different_value_replay', 'first_result_after_different_value_replay'}


def immutable_inputs(component):
    require(component == 'graph', 'Only the prescribed graph namespace')
    out = LAB / 'experiments' / IDENT
    packet_path = LAB / 'reports/attention_inner_FW_VJP_graph_component_v1_CPU_candidate.json'
    config_path = LAB / 'configs/attention_inner_FW_VJP_graph_component_v1.json'
    require(owned.sha(packet_path) == PACKET_SHA, 'Exact immutable graph packet required')
    packet = load(packet_path)
    require(owned.sha(config_path) == packet['config_sha256'], 'Exact immutable graph config required')
    expected = load(config_path)
    expected['source_sha256'].update({str(path.relative_to(ROOT)): owned.sha(path) for path in (packet_path, config_path)})
    manifest, owner = load(out / 'manifest.json'), load(out / 'parent_owned_v1.json')
    require(manifest == expected and manifest['id'] == IDENT
        and manifest['resource_request']['gpu_uuids'] == [GPU5_UUID], 'Exact original graph manifest/source/GPU5 required')
    start = manifest['command'].index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    allowed = [manifest['command'][start:], [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['command'][start:]]]
    require(owner['unit'] == manifest['unit'] and owner['allowed_cmdlines'] == allowed and owner['cmdline'] in allowed
        and type(owner['main_pid']) is int and owner['main_pid'] > 1
        and type(owner['main_start_ticks']) is int and owner['main_start_ticks'] > 0
        and len(owner['invocation_id']) == 32 and owner['unit'] in Path(owner['control_group']).parts,
        'Exact saved dynamic graph owner tuple required')
    admission = load(out / 'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == owned.sha(out / 'manifest.json')
        and admission['CPU_candidate_sha256'] == PACKET_SHA and admission['optimizer_steps'] == 0,
        'Exact original source-bound graph admission required')
    return out, manifest, owner


def bound(row, started, manifest, owner, manifest_sha):
    require(row['optimizer_steps'] == 0 and row['invocation_id'] == owner['invocation_id']
        and row['manifest_sha256'] == manifest_sha and row['source_sha256'] == manifest['source_sha256']
        and row['uuid'] == GPU5_UUID and row['contract'] == manifest['component_contract']
        and row['worker_pid'] == started['worker_pid'] and row['worker_start_ticks'] == started['worker_start_ticks']
        and row['actual_compute_capability'] == [12, 0], 'Exact original graph worker/source/zeroStep evidence required')


def classify(component, properties, started, report, manifest, owner, manifest_sha):
    require(component == 'graph', 'Only the prescribed graph namespace')
    bound(started, started, manifest, owner, manifest_sha)
    require(set(properties) == {'Result', 'ExecMainStatus'} and properties['ExecMainStatus'].isdigit(), 'Actual terminal outcome required')
    if properties != {'Result': 'success', 'ExecMainStatus': '0'}:
        if report is not None: bound(report, started, manifest, owner, manifest_sha)
        return {'classification': 'runtime_failure', 'strict_component_qualified': False, 'actual_exitcode': int(properties['ExecMainStatus'])}
    require(report is not None, 'Natural success requires actual strict result')
    bound(report, started, manifest, owner, manifest_sha)
    require(set(report['runs']) == ORDER and set(report['checks']) == PAIRS
        and all(set(pair) == LABELS for pair in report['checks'].values()), 'Full FW/all3VJP/fresh-result/replay checks required')
    flags = [test['exact_equal'] and test['raw_bytes_exact'] for pair in report['checks'].values() for test in pair.values()]
    require(type(report['strict_component_pass']) is bool and report['strict_component_pass'] == all(flags)
        and report['status'] == ('strict_component_pass' if all(flags) else 'strict_component_failed'), 'Actual strict-byte outcome inconsistent')
    require(report['setup']['charged_separately'] is True and report['different_value']['seed'] == 32611
        and report['different_value']['actual_replays'] == 1
        and set(report['input_sha256']) == set(report['different_value']['input_sha256']) == {'Q', 'K', 'V', 'dy'}
        and all(report['input_sha256'][name] != report['different_value']['input_sha256'][name] for name in report['input_sha256'])
        and report['fullmodel_or_caller_or_32k_qualified'] is False
        and report['end_to_end_50_percent_less_elapsed_verified'] is False, 'Exact one different-value replay/setup/component scope required')
    stream = report['actual_bound_execution_stream']
    require(stream['device'] == 'cuda:0' and type(stream['cuda_stream']) is int, 'Actual captured bound stream required')
    timings = [run['timing'] for run in report['runs'].values()] + [report['setup']['capture_first_API'],
        report['different_value']['baseline_timing'], report['different_value']['graph_timing']]
    for timing in timings:
        require(math.isfinite(timing['seconds']) and timing['seconds'] >= 0
            and 0 <= timing['peak_allocated_bytes'] <= timing['peak_reserved_bytes'] <= 4 * 2**30, 'Actual API timer/GPU4GiB bounds required')
    for memory in [timing['actual_owned_memory'] for timing in timings] + [report['actual_owned_memory']]:
        require(memory['cgroup'] == str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
            and memory['max_bytes'] == 8 * 2**30 and 0 <= memory['current_bytes'] <= memory['peak_bytes'] <= 8 * 2**30,
            'Saved owner-live whole8GiB memory required; no retired peak inference')
    return {'classification': 'strict_component_pass' if all(flags) else 'strict_byte_failure',
        'strict_component_qualified': all(flags), 'actual_exitcode': 0}


def completed_links(out, report):
    rows = []
    for phase, run in report['runs'].items():
        require(run['raw_tensors'] == link(out / (phase + '.safetensors')), 'Actual full B/graph/B raw bytes changed')
        rows.append(run['raw_tensors'])
    require(set(report['different_value']['raw_tensors']) == {'baseline', 'graph'}, 'Both different-value full outputs required')
    for phase, saved in report['different_value']['raw_tensors'].items():
        require(saved == link(out / ('different_value_' + phase + '.safetensors')), 'Actual different-value raw bytes changed')
        rows.append(saved)
    require(report['clear'] == link(out / 'graph_clear_v1.json'), 'Actual graph clear receipt changed')
    clear = load(out / 'graph_clear_v1.json')
    for key in ('optimizer_steps', 'invocation_id', 'manifest_sha256', 'source_sha256', 'uuid', 'contract', 'worker_pid', 'worker_start_ticks'):
        require(clear[key] == report[key], 'Clear receipt owner/source mismatch')
    require(clear['program_references_cleared'] is True and clear['global_empty_cache_called'] is False
        and clear['driver_VRAM_reclaimed_claimed'] is False and clear['retired_pool_reserved_bytes'] >= 0,
        'Actual safe one-capture clear, no fabricated driver reclamation required')
    return rows


def lifecycle_links(out):
    return {name: link(out / name) for name in ('graph_clear_v1.json', 'graph_poisoned_release_refused_v1.json') if (out / name).exists()}


# Retain the exact existing natural terminal, worker epoch, NVML and lease code.
_tree = ast.parse(inspect.getsource(previous.close))
_body = _tree.body[0].body
_index = next(i for i, node in enumerate(_body) if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == 'raw_links' for target in node.targets))
require(isinstance(_body[_index + 1], ast.If), 'Original completed raw boundary changed')
_body[_index:_index + 2] = ast.parse('raw_links = completed_links(out, report) if result_path.exists() else []').body
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str):
        _node.value = _node.value.replace('ROOT_actual_MLP_component_', 'ROOT_actual_attention_graph_component_')
    if isinstance(_node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == 'raw_outputs_rehashed' for key in _node.keys):
        _node.keys.append(ast.Constant('graph_lifecycle')); _node.values.append(ast.parse('lifecycle_links(out)', mode='eval').body)
_scope = {**previous.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
close = _scope['close']
end_exact_lease = previous.end_exact_lease


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': IDENT, 'packet_sha256': PACKET_SHA,
            'saved_runtime_owner_required': True, 'service_actions': 0})); return
    close('graph')


if __name__ == '__main__': main()
