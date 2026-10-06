"""ROOT-owned cold-process CUDA connection control; default is CPU dry."""
import ast
import inspect
from types import FunctionType
import launch_ROOT_V8_thirtytwo_stream_six_async_v1 as previous

globals().update({name: value for name, value in vars(previous).items() if not name.startswith('__')})
import V8_connections_fixed_six_async_v1 as leaf

READY = G / 'reports/ROOT_V8_connections_six_async_v1_CPU_preparation.json'
LEAF = Path(leaf.__file__).resolve()
ARM, EXPECTED_CONNECTIONS = 'eight_before', None
READY_SHA, PEER, PEER_SHA, PRECEDING_SHA = None, None, None, None
PRECEDING = G / 'reports/ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1.json'


def expected_environment():
    c.require(ARM in leaf.ARMS and type(EXPECTED_CONNECTIONS) is int
        and EXPECTED_CONNECTIONS == leaf.ARMS[ARM][1], 'Explicit matching arm/compute connections required')
    return {'CUDA_DEVICE_MAX_CONNECTIONS': str(EXPECTED_CONNECTIONS), 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}


_build_names = {
    'V8_thirtytwo_stream_fixed_six_async_v1_independent_source_review': 'V8_connections_fixed_six_async_v1_independent_source_review',
    'ROOT_V8_thirtytwo_stream_fixed_six_async_manifest_v1': 'ROOT_V8_connections_fixed_six_async_manifest_v1',
}
_connections_build_original = FunctionType(previous.build.__code__.replace(co_consts=tuple(
    _build_names.get(value, value) if isinstance(value, str) else value for value in previous.build.__code__.co_consts)),
    globals(), argdefs=previous.build.__defaults__)


def build():
    global O
    selection = leaf.configure(ARM, EXPECTED_CONNECTIONS)
    O = G / 'experiments' / selection['id']
    manifest, entry = _connections_build_original()
    original_entry_length = len(entry)
    command = manifest['command'][:-original_entry_length]
    entry.extend(['--arm', ARM, '--expected-connections', str(EXPECTED_CONNECTIONS)])
    c.require(command[-1].startswith('PYTHONPATH='), 'Exact original environment/entry boundary required')
    manifest['command'] = [*command, *(name + '=' + value for name, value in expected_environment().items()), *entry]
    manifest['connection_arm'] = ARM
    manifest['CUDA_connection_environment_before_Torch_required'] = expected_environment()
    manifest['preceding_closed_full_cycle_qualification'] = {'path': str(PRECEDING), 'sha256': PRECEDING_SHA,
        'pending_CPU_only': PRECEDING_SHA is None}
    return manifest, entry


def preceding_full_cycle():
    c.require(PRECEDING_SHA is not None, 'Actual closed full eight+MLP qualifier required before resources/CUDA')
    prior = c.checked(PRECEDING, PRECEDING_SHA)
    c.require(prior['kind'] == 'ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1'
        and prior['status'] == 'pass' and prior['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True
        and prior['same_original_CORE_numerics_raw_gates_preserved'] is True,
        'Exact actual closed eight+outer-MLP correctness qualification required; no speed predicate')
    complete = c.checked(Path(prior['inputs']['candidate']['arm_complete']['path']),
        prior['inputs']['candidate']['arm_complete']['sha256'])
    c.require(complete['kind'] == 'ROOT_actual_CURRENT_matched_arm_complete_v1' and complete['status'] == 'pass'
        and complete['arm'] == 'candidate' and complete['all_GPU_phases_complete'] is True,
        'Previous candidate update/export and original fresh phases must be complete')
    update = c.checked(Path(complete['update_closure']['path']), complete['update_closure']['sha256'])
    fresh = c.checked(Path(complete['fresh_closure']['path']), complete['fresh_closure']['sha256'])
    update_manifest = c.checked(Path(update['manifest']['path']), update['manifest']['sha256'])
    c.require(update_manifest['id'] == 'RESUMNATIVEK6UPDATECURRENTOUTERMLP1'
        and update['kind'] == 'ROOT_actual_CURRENT_update_natural_terminal_v1' and update['status'] == 'pass'
        and update['ended_lease']['ended'] is True and update['original_worker_epoch_gone'] is True
        and update['selected_GPU_apps_absent'] is True,
        'Exact previous outer-MLP update epoch and ended lease required')
    c.require(fresh['kind'] == 'ROOT_actual_CURRENT_original_factory_fresh_natural_terminal_v1'
        and fresh['status'] == 'pass' and fresh['ended_lease']['ended'] is True
        and fresh['actual_terminal']['state'] == 'inactive' and fresh['actual_terminal']['main_pid'] == 0
        and fresh['original_worker_epochs_gone'] is fresh['selected_GPU_apps_absent'] is True
        and fresh['optimizer_steps'] == 0 and fresh['restored_updates_completed'] == 5
        and set(fresh['all6_restore_rank']) == {str(rank) for rank in range(6)},
        'Exact all-six naturally closed original fresh and ended lease required')
    return prior


def validate_connection_result(result):
    c.require(result['connection_arm'] == ARM
        and result['CUDA_connection_environment_before_Torch'] == expected_environment(),
        'Coordinator must attest this exact pre-Torch connection intervention')


_validate_original = FunctionType(previous.validate_component_rank.__code__, globals(),
    argdefs=previous.validate_component_rank.__defaults__)


def validate_component_rank(row):
    validate_connection_result(row)
    return _validate_original(row)


_execute_tree = ast.parse(inspect.getsource(previous.execute))
_execute_body = _execute_tree.body[0].body
c.require(len(_execute_body) > 3 and isinstance(_execute_body[0], ast.Assign)
    and ast.unparse(_execute_body[0]) == 'prior = c.checked(PRECEDING, PRECEDING_SHA)'
    and isinstance(_execute_body[2], ast.For)
    and ast.unparse(_execute_body[3]).startswith('resources = c.live_preflight('),
    'Exact old preceding-component gate before live preflight required')
_execute_body[:3] = ast.parse('prior = preceding_full_cycle()').body
_counts = {'kind': 0, 'preceding': 0, 'result': 0}
for _node in ast.walk(_execute_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'V8_thirtytwo_stream_fixed_six_async_component_result_v1':
        _node.value = 'V8_connections_fixed_six_async_component_result_v1'; _counts['kind'] += 1
    elif isinstance(_node, ast.Constant) and _node.value == 'preceding_closed_MLP':
        _node.value = 'preceding_closed_full_cycle_qualification'; _counts['preceding'] += 1
for _index, _statement in enumerate(_execute_body):
    if isinstance(_statement, ast.Assign) and ast.unparse(_statement) == "result = c.load(O / 'result.json')":
        _execute_body[_index + 1:_index + 1] = ast.parse('validate_connection_result(result)').body
        _counts['result'] += 1
        break
c.require(_counts == {'kind': 1, 'preceding': 1, 'result': 1}, 'Only truthful identity/connection/preceding-proof seams allowed')
exec(compile(ast.fix_missing_locations(_execute_tree), __file__, 'exec'), globals())


def main():
    global ARM, EXPECTED_CONNECTIONS, READY_SHA, PEER, PEER_SHA, PRECEDING, PRECEDING_SHA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--arm', choices=tuple(leaf.ARMS), required=True)
    parser.add_argument('--expected-connections', type=int, choices=(8, 32), required=True)
    parser.add_argument('--preparation-sha')
    parser.add_argument('--worker-review', type=Path)
    parser.add_argument('--worker-review-sha')
    parser.add_argument('--preceding-qualification', type=Path, default=PRECEDING)
    parser.add_argument('--preceding-qualification-sha')
    args = parser.parse_args()
    ARM, EXPECTED_CONNECTIONS = args.arm, args.expected_connections
    READY_SHA, PEER, PEER_SHA = args.preparation_sha, args.worker_review, args.worker_review_sha
    PRECEDING, PRECEDING_SHA = args.preceding_qualification, args.preceding_qualification_sha
    expected_environment()
    c.require(not args.execute or all(value is not None for value in (READY_SHA, PEER, PEER_SHA, PRECEDING_SHA)),
        'Exact preparation/worker review/closed full-cycle qualification required before execute')
    manifest, entry = build()
    if args.execute:
        execute(manifest, entry)
    else:
        print(json.dumps({'status': 'CPU_dry_only', 'manifest': manifest, 'allowed_owner_cmdlines': [entry]}))


if __name__ == '__main__':
    main()
