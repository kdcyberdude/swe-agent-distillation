"""ROOT closed-input reader; default compiles source without reading raw state."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from types import FunctionType

import root_verify_actual_completed_BASE_shared_MLP_cycle_v1 as mlp
import root_close_actual_BASE_shared_host_MLP_stream_cycle_v1 as close

LAB = close.LAB
MLP_SOURCE = Path(mlp.__file__)
MLP_SHA = '805b6004f2c6b5c9e3a7083ac208daf440d0cacba7b777905ed4b428d188b856'
OUTPUT = LAB / 'reports/ROOT_actual_BASE_shared_host_MLP_stream_cycle_qualification_v1.json'
BACKEND = 'gemma_V8_four_stable_streams_component_v1'
IMPORTS = {'launch_BASE_shared_host_cycle_parent_v2': 'launch_BASE_shared_host_MLP_stream_cycle_parent_v1',
    'BASE_shared_host_cycle_common_v2': 'BASE_shared_host_MLP_stream_cycle_common_v1'}
REPLACEMENTS = {**mlp.REPLACEMENTS,
    'experiments/RESUMBASESHARED1': 'experiments/' + close.OUT.name,
    'RESUMBASESHARED1': close.OUT.name,
    'root_actual_natural_terminal_before_p3_serving_v1.json': close.TERMINAL,
    'ROOT_actual_BASE_shared_host_cycle_natural_terminal_v1':
        'ROOT_actual_BASE_shared_host_MLP_stream_cycle_natural_terminal_v1',
    'ROOT_actual_BASE_shared_host_exact_lease_closed_v1':
        'ROOT_actual_BASE_shared_host_MLP_stream_exact_lease_closed_v1',
    'ROOT_actual_BASE_shared_host_cycle_qualification_v1':
        'ROOT_actual_BASE_shared_host_MLP_stream_cycle_qualification_v1'}


def require_four_streams(rows, require):
    require(set(rows) == set(map(str, range(6))), 'Actual six stream update rows required')
    for row in rows.values():
        backward = row['backward']; state = backward['actual_four_stream_scope']
        stats = state['scope_statistics']
        require(backward['stream_scope_closed_before_gradient_inspection'] is True
            and backward['stream_scope_closed_before_step'] is True
            and backward['attention_execution_profile'] == BACKEND
            and state['enabled'] is True and state['all61_original_configs_restored'] is True,
            'Actual used four-stream scope/config restoration must precede inspection and Step')
        require(stats['closed'] is stats['state_cleared'] is stats['all_streams_fenced'] is True
            and stats['fenced_streams'] == [True] * 4
            and len(stats['stream_handles']) == len(set(stats['stream_handles'])) == 4
            and all(type(handle) is int for handle in stats['stream_handles'])
            and all(type(stats[key]) is int for key in ('eligible_forwards', 'eligible_backwards',
                'inner_calls', 'drained_calls', 'max_pending_calls', 'fallback_forwards'))
            and stats['eligible_forwards'] >= stats['eligible_backwards'] > 0
            and stats['inner_calls'] == stats['drained_calls'] > 0 and 0 < stats['max_pending_calls'] <= 4
            and stats['fallback_forwards'] == 0 and stats['fallback_lengths'] == {},
            'Bounded full144 original calls must use, drain, fence and clear four distinct streams')


def prepared_tree(fixed=None):
    if close.sha(MLP_SOURCE) != MLP_SHA:
        raise RuntimeError('Exact verified MLP reader source required')
    fixed = fixed if fixed is not None else {name: 'ACTUAL_COMPLETION_PIN_PENDING' for name in close.FIXED_NAMES}
    namespace = {**mlp.prepared_tree.__globals__, 'FIXED': fixed, 'IMPORTS': IMPORTS,
        'REPLACEMENTS': REPLACEMENTS, 'OBSERVATION': close.INPUTS}
    tree = FunctionType(mlp.prepared_tree.__code__, namespace)()
    verify = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'verify')
    index = [i for i, node in enumerate(verify.body) if isinstance(node, ast.Assign)
        and ast.unparse(node) == "exact = common.compare_completed(baseline, {'rows': rows})"]
    if len(index) != 1: raise RuntimeError('Exact original all-state comparison boundary required')
    verify.body[index[0]:index[0]] = ast.parse("require_four_streams(rows['update'], require)\nremember(MLP_SOURCE, pins)").body
    result = verify.body[-1].value
    result.keys.append(ast.Constant('actual_four_stable_stream_profiles'))
    result.values.append(ast.parse("{rank: row['backward']['actual_four_stream_scope'] for rank, row in rows['update'].items()}", mode='eval').body)
    return ast.fix_missing_locations(tree)


def execute(inputs_sha, output):
    if not inputs_sha or close.sha(close.INPUTS) != inputs_sha:
        raise RuntimeError('Actual create-only closed-inputs descriptor SHA required')
    inputs = json.loads(close.INPUTS.read_text())
    if not (inputs['kind'] == 'ROOT_actual_BASE_shared_host_MLP_stream_closed_inputs_v1'
            and inputs['id'] == close.OUT.name and inputs['actual_service_success'] is True
            and tuple(inputs['original_owner'][key] for key in ('main_pid', 'main_start_ticks', 'invocation_id')) == close.OWNER
            and set(inputs['fixed']) == set(close.FIXED_NAMES)
            and all(inputs['fixed'].get(name) == digest for name, digest in close.INITIAL_PINS.items())
            and inputs['closure_helper'] == {'path': str(Path(close.__file__).resolve()), 'sha256': close.sha(close.__file__)}
            and inputs['qualification_claimed'] is False and inputs['campaign_counter_mutations'] == 0):
        raise RuntimeError('Exact successful closed full-stream launch inputs required; failures remain unqualified')
    output = output.resolve()
    if not output.is_relative_to(LAB / 'reports') or output.suffix != '.json':
        raise RuntimeError('Create-only report output under lab reports required')
    namespace = {'__file__': __file__, '__name__': 'ROOT_closed_stream_verifier', 'CORE': mlp.CORE,
        'MLP_SOURCE': MLP_SOURCE, 'require_MLP_cache': mlp.require_MLP_cache, 'require_four_streams': require_four_streams}
    exec(compile(prepared_tree(inputs['fixed']), __file__, 'exec'), namespace)
    result = namespace['verify']()
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True); handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    directory = os.open(output.parent, os.O_RDONLY)
    try: os.fsync(directory)
    finally: os.close(directory)
    return {key: result[key] for key in ('actual_BASE_full144_correctness_qualified',
        'captured_input_cycle_half_elapsed_verified', 'observed_candidate_seconds', 'CUDA_initialized')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--closed-inputs-sha')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.execute: row = execute(args.closed_inputs_sha, args.output)
    else:
        compile(prepared_tree(), __file__, 'exec')
        row = {'status': 'CPU_closed_reader_source_only_completion_pins_pending', 'runtime_actions': 0,
            'qualification_claimed': False, 'output': str(args.output), 'closed_inputs': str(close.INPUTS)}
    print(json.dumps(row)); return row


if __name__ == '__main__': main()
