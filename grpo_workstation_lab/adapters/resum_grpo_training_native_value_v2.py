"""One unchanged-policy K6 step with independent native head values.

The original native backbone is shared with acting. Selected CURRENT density is
computed independently from its raw logits and committed token, without reading
the behavior logprob. The disclosed custom learner VJP remains a surrogate.
"""
import ast
import inspect
from types import FunctionType

import resum_grpo_training_native_value_v1 as _native_value_source_v2

for name, value in _native_value_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _native_value_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _native_value_source_v2.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

SOURCE_RECORD = LAB / 'reports/resum_grpo_training_native_value_v2_CPU_candidate.json'
ADMISSIONS = LAB / 'orchestration/resum_grpo_training_native_value_admissions_v2.json'
HEAD_MODE = 'shared_native_backbone_independent_current_head'
_BASE_CONTRACT = {**_BASE_CONTRACT, 'kind': 'resum_grpo_training_native_value_v2',
    'shared_native_backbone_current_head_mode': HEAD_MODE,
    'shared_native_backbone_claim': True, 'independent_second_backbone_claim': False,
    'current_head_capture_requires_unchanged_policy_and_single_update': True}
CONTRACT = dict(_BASE_CONTRACT)


def independent_head_values(binding, case, item, request_ids):
    from native_current_head_verify_v1 import verify_call
    if binding['policy']['version'] != 'base':
        raise ValueError('Updated-policy head capture requires an admitted adapter-byte witness')
    verified = verify_call(binding, case, item['actual_HTTP'])
    if (verified['response_id'] in request_ids
        or verified['density_basis'] != HEAD_MODE
        or verified['policy_unchanged_single_update_required'] is not True
        or verified['forced_sampling_logprobs_used_as_current'] is not False
        or verified['original_behavior_scores_replaced'] is not False
        or verified['action_positions'] != case['action_positions']
        or len(verified['current_native_logprobs']) != len(case['generated'])):
        raise ValueError('Every original action requires independent raw CURRENT head density')
    request_ids.add(verified['response_id'])
    return verified['current_native_logprobs']


# Extend one typed branch of the unchanged complete-group parser. Original
# behavior, original call order, exact policy identity and coverage checks stay.
_head_tree = ast.parse(inspect.getsource(_native_value_source_v2.verify_native_values))
_head_tree.body[0].name = '_native_head_parser_impl'
_head_insertions = 0
class HeadMode(ast.NodeTransformer):
    def visit_If(self, node):
        global _head_insertions
        if ast.unparse(node.test) == "item.get('density_mode') == 'native_autoregressive_forced_decode'":
            _head_insertions += 1
            branch = ast.parse("if item.get('density_mode') == HEAD_MODE:\n"
                "    values[key] = independent_head_values(binding, case, item, request_ids)\n"
                "    continue\n").body[0]
            return [branch, node]
        return self.generic_visit(node)
_head_tree = HeadMode().visit(_head_tree)
if _head_insertions != 1:
    raise ValueError('Pinned complete-group density parser branch changed')
exec(compile(ast.fix_missing_locations(_head_tree), __file__, 'exec'), globals())


def verify_native_values(path):
    if path is None:
        raise ValueError('A nonzero-variance update requires --native-current-values')
    proof = plain_json.loads(path.read_text())
    if not proof.get('cases') or any(item.get('density_mode') != HEAD_MODE for item in proof['cases']):
        raise ValueError('V2 requires independent head capture for every original acting call')
    return _native_head_parser_impl(path)


def _head_admission_literal(value):
    if isinstance(value, str):
        return {'resum_grpo_training_native_value_admissions_v1': 'resum_grpo_training_native_value_admissions_v2',
            'resum_grpo_training_native_value_v1_source_review': 'resum_grpo_training_native_value_v2_source_review'}.get(value, value)
    return value
_parent_admission = FunctionType(_parent_admission.__code__.replace(co_consts=tuple(
    _head_admission_literal(value) for value in _parent_admission.__code__.co_consts)), globals())


# An all-zero genuine group needs neither a native artifact nor an optimizer
# admission. The inherited update exits before both; only CLI syntax changes.
_cli_tree = ast.parse(inspect.getsource(_native_value_source_v2.main))
_cli_changes = 0
for index, node in enumerate(_cli_tree.body[0].body):
    if (isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple)
        and [item.value for item in node.iter.elts] == ['rollouts', 'provenance', 'output', 'native-current-values']):
        node.iter.elts = node.iter.elts[:3]
        _cli_tree.body[0].body.insert(index + 1, ast.parse(
            "parser.add_argument('--native-current-values', type=Path)").body[0])
        _cli_changes += 1
        break
if _cli_changes != 1:
    raise ValueError('Pinned native-current CLI shape changed')
exec(compile(ast.fix_missing_locations(_cli_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
