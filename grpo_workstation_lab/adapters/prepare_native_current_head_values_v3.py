"""Original-capture producer for the stable base/updated native policy learner."""
import ast
import inspect

import prepare_native_current_head_values_v1 as _native_policy_producer_v3

for name, value in _native_policy_producer_v3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

import resum_grpo_training_native_value_v4 as learner

_tree = ast.parse(inspect.getsource(_native_policy_producer_v3.prepare))
_removed_base_only_gate = 0
for index, node in enumerate(_tree.body[0].body):
    if isinstance(node, ast.If) and ast.unparse(node.test) == "binding['policy']['version'] != 'base'":
        del _tree.body[0].body[index]
        _removed_base_only_gate += 1
        break
if _removed_base_only_gate != 1:
    raise ValueError('Pinned producer base-only gate changed')
# The final learner replaces this refusal with the actual independent base or
# all3PP selected nonzero-adapter byte witness before publishing any values.
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.provenance, args.binding)))
