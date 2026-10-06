"""ROOT-owned mixed compute-connections diagnostic; default CPU dry."""
import ast
import inspect
from types import FunctionType
import launch_ROOT_V8_thirtytwo_stream_six_async_v1 as previous
import launch_ROOT_V8_connections_six_async_v1 as controls_parent

globals().update({name: value for name, value in vars(previous).items() if not name.startswith('__')})
import V8_mixed_connections_fixed_six_async_v1 as leaf

O = G / 'experiments' / leaf.IDENT
READY = G / 'reports/ROOT_V8_mixed_connections_six_async_v1_CPU_preparation.json'
LEAF = Path(leaf.__file__).resolve()
READY_SHA, PEER, PEER_SHA = None, None, None
PRECEDING = G / 'reports/ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1.json'
PRECEDING_SHA = '0e5aae8da957f4b6bbf8c874e2d74fbcb574a2ffd5ebb99269bef90722c6d5d0'
CONTROLS = G / 'reports/ROOT_actual_V8_connections_three_cold_controls_closed_v1.json'
CONTROLS_SHA = '80a2a4b4d329c453c016ac3d4271e4699c88e5dfe17ad40e7ee07ae33a8c4009'
READOUT = G / 'reports/ROOT_V8_connections_three_controls_CPU_readout_v1.json'
READOUT_SHA = '43ac2faf62d1ef93fe4cc5ee419ab5459ca9a7e8e946efcea0ea0389bb7d66be'


def bind(function):
    value = FunctionType(function.__code__, globals(), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


_build_names = {
    'V8_thirtytwo_stream_fixed_six_async_v1_independent_source_review': 'V8_mixed_connections_fixed_six_async_v1_independent_source_review',
    'ROOT_V8_thirtytwo_stream_fixed_six_async_manifest_v1': 'ROOT_V8_mixed_connections_fixed_six_async_manifest_v1',
}
_build_original = FunctionType(previous.build.__code__.replace(co_consts=tuple(
    _build_names.get(value, value) if isinstance(value, str) else value for value in previous.build.__code__.co_consts)),
    globals(), argdefs=previous.build.__defaults__)
_preceding_full_cycle = bind(controls_parent.preceding_full_cycle)
_validate_original = bind(previous.validate_component_rank)


def build():
    manifest, entry = _build_original()
    prefix = manifest['command'][:-len(entry)]
    c.require(prefix[-1].startswith('PYTHONPATH='), 'Exact original environment/entry boundary required')
    manifest['command'] = [*prefix, *(name + '=' + value for name, value in leaf.expected_environment().items()), *entry]
    manifest['connection_arm'] = 'mixed'
    manifest['CUDA_connection_environment_before_Torch_required'] = leaf.expected_environment()
    manifest['compute_connections_by_physical_rank'] = list(leaf.CONNECTIONS_BY_RANK)
    manifest['preceding_closed_proofs'] = [link(path) for path in (PRECEDING, CONTROLS, READOUT)]
    return manifest, entry


def preceding_proofs():
    prior = _preceding_full_cycle()
    sequence = c.checked(CONTROLS, CONTROLS_SHA)
    c.require(sequence['kind'] == 'ROOT_actual_V8_connections_three_cold_controls_closed_v1'
        and sequence['status'] == 'pass' and [(row['arm'], row['expected_connections']) for row in sequence['arms']]
        == [('eight_before', 8), ('thirtytwo', 32), ('eight_after', 8)],
        'Exact three cold owned connection controls must precede mixed resources/CUDA')
    for row in sequence['arms']:
        closed = c.checked(Path(row['closed']['path']), row['closed']['sha256'])
        c.require(closed['status'] == 'pass' and closed['lease']['ended'] is True,
            'All three actual control leases must be naturally closed')
    readout = c.checked(READOUT, READOUT_SHA)
    c.require(readout['kind'] == 'ROOT_V8_connections_three_controls_CPU_readout_v1'
        and readout['status'] == 'pass_metadata_analysis_only'
        and readout['inputs']['final_sequence'] == {'path': str(CONTROLS), 'sha256': CONTROLS_SHA},
        'Exact closed-control metadata readout required; no inferred full-model proof')
    return prior


def validate_connection_result(result, rank=None):
    c.require(result['connection_arm'] == 'mixed'
        and result['CUDA_connection_environment_before_Torch'] == leaf.expected_environment(rank),
        'Exact coordinator/rank mixed pre-Torch connection attestation required')


def validate_component_rank(row):
    validate_connection_result(row, row['physical_index'])
    return _validate_original(row)


_execute_tree = ast.parse(inspect.getsource(previous.execute))
_execute_body = _execute_tree.body[0].body
c.require(len(_execute_body) > 3 and ast.unparse(_execute_body[0]) == 'prior = c.checked(PRECEDING, PRECEDING_SHA)'
    and isinstance(_execute_body[2], ast.For)
    and ast.unparse(_execute_body[3]).startswith('resources = c.live_preflight('),
    'Exact inherited preceding-proof boundary before live preflight required')
_execute_body[:3] = ast.parse('prior = preceding_proofs()').body
_counts = {'kind': 0, 'preceding': 0, 'result': 0}
for _node in ast.walk(_execute_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'V8_thirtytwo_stream_fixed_six_async_component_result_v1':
        _node.value = 'V8_mixed_connections_fixed_six_async_component_result_v1'; _counts['kind'] += 1
    elif isinstance(_node, ast.Constant) and _node.value == 'preceding_closed_MLP':
        _node.value = 'preceding_closed_full_cycle_qualification'; _counts['preceding'] += 1
for _index, _statement in enumerate(_execute_body):
    if isinstance(_statement, ast.Assign) and ast.unparse(_statement) == "result = c.load(O / 'result.json')":
        _execute_body[_index + 1:_index + 1] = ast.parse('validate_connection_result(result)').body
        _counts['result'] += 1
        break
c.require(_counts == {'kind': 1, 'preceding': 1, 'result': 1}, 'Only proof/environment/truthful result seams may change')
exec(compile(ast.fix_missing_locations(_execute_tree), __file__, 'exec'), globals())


def main():
    global READY_SHA, PEER, PEER_SHA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--preparation-sha')
    parser.add_argument('--worker-review', type=Path)
    parser.add_argument('--worker-review-sha')
    args = parser.parse_args()
    READY_SHA, PEER, PEER_SHA = args.preparation_sha, args.worker_review, args.worker_review_sha
    c.require(not args.execute or all(value is not None for value in (READY_SHA, PEER, PEER_SHA)),
        'Exact preparation and independent worker review required before execute')
    manifest, entry = build()
    if args.execute:
        execute(manifest, entry)
    else:
        print(json.dumps({'status': 'CPU_dry_only', 'manifest': manifest, 'allowed_owner_cmdlines': [entry]}))


if __name__ == '__main__':
    main()
