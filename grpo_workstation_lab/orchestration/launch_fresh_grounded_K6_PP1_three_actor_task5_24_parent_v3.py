"""Source-reviewed missing-model_path fix; original214GiB pool and seeds retained."""
import ast
import copy
from types import FunctionType
import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v2 as _validator_parent_source_v3

for name, value in _validator_parent_source_v3.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _validator_parent_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _validator_parent_source_v3.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound

PACKET = LAB / 'reports/PP1_three_actor_K6_model_path_v1_CPU_hotfix.json'
RUNNER = LAB / 'adapters/fresh_grounded_K6_capture_PP1_three_actor_v3.py'
PRE_MODEL_FAILURE = {'path': str(LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER2/root_actual_pre_HTTP_failure_and_terminal_v1.json'),
    'sha256': 'b34a7581291296cc69f9a4ec73eb276e3066afddb79a80d3a5e7c2e0e27e1326'}
_original_build_v3 = build


def build(args, bundle):
    manifest = _original_build_v3(args, bundle)
    manifest.update(independent_validator_review=args.validator_review,
        preserved_pre_model_infrastructure_failure=PRE_MODEL_FAILURE)
    return manifest


def validator_review(spec):
    row = gate.prior.review_gate(spec, 'PP1_three_actor_K6_model_path_v1_independent_source_review', PACKET)
    c.require(row['reviewed_packet'] == {'path': str(PACKET), 'sha256': c.sha(PACKET)},
        'Exact reviewed missing-model_path hotfix packet required')
    return row


_original_bind_live_v3 = bind_live


def bind_live(manifest, bundle_path):
    validator_review(manifest['independent_validator_review'])
    c.require(c.sha(Path(PRE_MODEL_FAILURE['path'])) == PRE_MODEL_FAILURE['sha256'],
        'Original pre-model infrastructure failure must remain preserved')
    pins = _original_bind_live_v3(manifest, bundle_path)
    pins.update(gate.pinned(manifest['independent_validator_review']))
    pins.update(gate.pinned(PRE_MODEL_FAILURE))
    return pins


_main_tree_v3 = copy.deepcopy(_validator_parent_source_v3._main_tree_v2)
_main_changes_v3 = {'options': 0, 'specs': 0}
for node in ast.walk(_main_tree_v3):
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('first-cycle', 'launch-review', 'learner-review', 'single-launch-review', 'resource-review')":
        node.elts.append(ast.Constant('validator-review')); _main_changes_v3['options'] += 1
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('first_cycle', 'launch_review', 'learner_review', 'single_launch_review', 'resource_review')":
        node.elts.append(ast.Constant('validator_review')); _main_changes_v3['specs'] += 1
assert _main_changes_v3 == {'options': 1, 'specs': 1}, 'Exact original reviewed parent CLI boundary required'
exec(compile(ast.fix_missing_locations(_main_tree_v3), __file__, 'exec'), globals())

if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-updated-ready']: print(json.dumps(cpu_updated_ready(json.load(sys.stdin))), flush=True)
    else: main()
