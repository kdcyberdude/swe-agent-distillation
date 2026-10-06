"""Original raw HTTP producer with an explicit per-attempt three-actor bundle."""
import ast
import copy

import prepare_native_current_head_values_v3 as _producer_source_v5
for name, value in _producer_source_v5.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
import resum_grpo_training_native_value_v6 as learner
import PP1_three_actor_binding_v1 as multi

# The original V3 producer retains the old raw-body/source checks and updated-policy support.
_producer_tree_v5 = copy.deepcopy(_producer_source_v5._tree)
_producer_changes_v5 = {'binding': 0, 'case': 0, 'schema': 0, 'kind': 0, 'header': 0, 'item': 0}
for node in ast.walk(_producer_tree_v5):
    if isinstance(node, ast.Assign) and ast.unparse(node) == 'binding = learner.capture.validate_binding(learner.plain_json.loads(binding_path.read_text()))':
        node.value = ast.parse("multi.validate_group_bundle(group, learner.plain_json.loads(binding_path.read_text()))['actors'][0]", mode='eval').body
        _producer_changes_v5['binding'] += 1
    if isinstance(node, ast.For) and ast.unparse(node.iter) == "group['all_agent_cases']":
        node.body.insert(0, ast.parse("binding = multi.case_binding(group, group['actor_binding_bundle'], case)").body[0])
        _producer_changes_v5['case'] += 1
    if isinstance(node, ast.Dict):
        fields = [key.value if isinstance(key, ast.Constant) else None for key in node.keys]
        if fields[:3] == ['schema_version', 'kind', 'status']:
            node.values[fields.index('schema_version')] = ast.Constant(2); _producer_changes_v5['schema'] += 1
            node.values[fields.index('kind')] = ast.Constant('resum_multi_actor_native_current_action_values_v1'); _producer_changes_v5['kind'] += 1
            node.keys[fields.index('binding')] = ast.Constant('actor_binding_bundle')
            node.values[fields.index('binding')] = ast.parse("group['actor_binding_bundle']", mode='eval').body
            _producer_changes_v5['header'] += 1
        if fields[:2] == ['rollout_id', 'episode_segment_index']:
            for key in ('acting_actor_index', 'acting_binding_sha256'):
                node.keys.append(ast.Constant(key)); node.values.append(ast.parse("case['" + key + "']", mode='eval').body)
            _producer_changes_v5['item'] += 1
if _producer_changes_v5 != {'binding': 1, 'case': 1, 'schema': 1, 'kind': 1, 'header': 1, 'item': 1}:
    raise ValueError('Exact original raw producer boundaries required')
exec(compile(ast.fix_missing_locations(_producer_tree_v5), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provenance', type=Path, required=True); parser.add_argument('--bindings', type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(prepare(args.provenance, args.bindings)))
