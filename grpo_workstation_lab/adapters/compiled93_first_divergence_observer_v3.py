"""V2 row observation with the actual provenance schema and bounded failure receipts."""
import ast
import inspect
import json
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import compiled93_first_divergence_observer_v2 as previous
import compiled93_first_divergence_observer_v1 as base


class ObservationFailure(RuntimeError):
    pass


def observation_require(value, message):
    if not value:
        raise ObservationFailure(message)


_scope = {**previous._scope, '_DISABLED': False}
_scope['ownership'] = SimpleNamespace(**{**base.ownership.__dict__, 'require': observation_require})
for _name, _value in tuple(previous._scope.items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is previous._scope:
        _scope[_name] = FunctionType(_value.__code__, _scope, _name,
            _value.__defaults__, _value.__closure__)


def record_failure(phase, error):
    scope = _scope
    scope['_DISABLED'] = True
    scope['_CONTEXT'] = None
    scope['_PENDING'].clear()
    from vllm.distributed.parallel_state import get_pp_group
    rank = get_pp_group().rank_in_group
    receipt = {'kind': 'compiled93_first_divergence_observation_failure_v1',
        'status': 'observer_failed_native_result_preserved', 'phase': phase,
        'error_type': type(error).__name__, 'error': str(error), 'pp_rank': rank,
        'pid': os.getpid(), 'invocation_id': os.environ['INVOCATION_ID'],
        'observer_config_sha256': scope['_CONFIG_SHA'], 'trace_qualified': False,
        'optimizer_admission': False, 'native_model_error_suppressed': False}
    path = Path(scope['_CONFIG']['output_directory']) / f'pp{rank}_first_divergence_failure.json'
    try:
        with path.open('x') as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True)
    except OSError as write_error:
        print(json.dumps({**receipt, 'failure_receipt_write_error': str(write_error)}), file=sys.stderr, flush=True)


_scope.update({'ObservationFailure': ObservationFailure, 'record_failure': record_failure})
_tree = ast.parse(inspect.getsource(base.install))
_changes = []
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'compiled93_first_divergence_observer_config_v1':
        _node.value = 'compiled93_first_divergence_observer_config_v3'
        _changes.append('V3_namespace')
    if isinstance(_node, ast.Constant) and _node.value == '_grpo_v2_requests':
        _node.value = '_grpo_trace_provenance'
        _changes.append('all_PP_provenance')
    if isinstance(_node, ast.Constant) and _node.value == 'density_basis':
        _node.value = 'trace_origin'
        _changes.append('actual_trace_origin_schema')
    if isinstance(_node, ast.FunctionDef) and _node.name in ('observed_prepare', 'observed_execute'):
        # The original prepare/execute invocation stays outside this handler.
        # CUDA/model exceptions propagate; only our metadata and validation failures are isolated.
        split = 2 if _node.name == 'observed_prepare' else 1
        retained = _node.body[:split]
        remaining = _node.body[split:]
        if _node.name == 'observed_prepare':
            remaining[:0] = ast.parse('if _DISABLED:\n    return batch').body
            for statement in remaining:
                if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_CONTEXT' for t in statement.targets) and isinstance(statement.value, ast.Dict):
                    statement.value.keys.extend([ast.Constant('actual_V5_native_request_receipt_observed'), ast.Constant('this_is_per_rank_sampling_evidence')])
                    statement.value.values.extend(ast.parse("[witness['actual_V5_native_request_receipt_observed'], witness['this_is_per_rank_sampling_evidence']]", mode='eval').body.elts)
                    index = remaining.index(statement)
                    remaining[index:index] = ast.parse("ownership.require(isinstance(witness['trace_origin'], str) and witness['actual_V5_native_request_receipt_observed'] is True and witness['this_is_per_rank_sampling_evidence'] is False, 'Actual all-PP trace provenance types differ')").body
                    break
        else:
            remaining[:0] = ast.parse('if _DISABLED:\n    return result').body
        phase = _node.name.removeprefix('observed_')
        result_name = 'batch' if phase == 'prepare' else 'result'
        handler = ast.parse(f"try:\n    pass\nexcept (KeyError, ObservationFailure) as error:\n    record_failure('{phase}', error)\n    return {result_name}").body[0]
        handler.body = remaining
        _node.body = retained + [handler]
        _changes.append('isolate_' + phase + '_observation_failure_after_original_return')
base.ownership.require(sorted(_changes) == sorted(['V3_namespace', 'all_PP_provenance',
    'actual_trace_origin_schema', 'actual_trace_origin_schema',
    'isolate_prepare_observation_failure_after_original_return',
    'isolate_execute_observation_failure_after_original_return']), 'Exact V3 observer edits required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
install = _scope['install']
make_copy = _scope['make_copy']
