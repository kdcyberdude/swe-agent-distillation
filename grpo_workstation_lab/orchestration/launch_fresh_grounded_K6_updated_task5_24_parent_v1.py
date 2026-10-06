"""Fresh #5/24-call updated iterations with actual update history kept separate."""
import ast
import copy
import inspect
from types import FunctionType

import launch_fresh_grounded_K6_updated_parent_v2 as _task5_updated_source_v1

for name, value in _task5_updated_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _task5_updated_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _task5_updated_source_v1.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

PACKET = LAB / 'reports/fresh_grounded_K6_updated_task5_24_collector_v1_CPU_candidate.json'
ENTRY = LAB / 'adapters/fresh_grounded_K6_group_entry_task5_24_v1.py'
PLAN = LAB / 'orchestration/prespecified_fastapi14301_updated_K6_task5_24_plan_v1.json'
UPDATED_ACTOR_PACKET = LAB / 'reports/resume_head_updated_acting_actor_parent_v3_current_boot_CPU_candidate.json'
UPDATED_ACTOR_PACKET_SHA = 'eb6c7ca75e7970b466343e9da5718a5d78b34069d7b81ebfd9ae125a4af1614d'
FROZEN_COMPACTOR_PACKET = LAB / 'reports/resume_frozen_compactor_actor_parent_v2_current_boot_focused_CPU_candidate.json'
FROZEN_COMPACTOR_PACKET_SHA = '62695c0826485000a653880e3a2e210fe9bd0a83c736b0b107668a94d68d0acd'
_task5_iteration_build = build
_task5_iteration_bind = bind_live
_task5_iteration_pins = source_pins

# Preserve original role/qualification gates, changing only canonical task and call cap.
_tree = ast.parse(inspect.getsource(_task5_updated_source_v1._semantics_source_v2.build))
_tree.body[0].name = '_semantics_build_v2'
_tasks = _numbers = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Constant) and node.value == 'requests_7505':
        node.value = 'fastapi_14301'; _tasks += 1
    if isinstance(node, ast.Compare) and ast.unparse(node) == 'c.train_task(args.task)[0] == 8':
        node.comparators[0] = ast.Constant(5); _numbers += 1
    if isinstance(node, ast.Constant) and node.value == 'Fresh updated iteration 2..6, canonical #8 and observed-workload bounds required':
        node.value = 'Fresh updated iteration 2..6, canonical #5 and observed-workload bounds required'
assert (_tasks, _numbers) == (1, 1), 'Exact original canonical task guard required'
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

_call_tree = ast.parse(inspect.getsource(_updated_collector_source_v1.build))
_call_tree.body[0].name = '_generic_build'
_caps = 0
for node in ast.walk(_call_tree):
    if isinstance(node, ast.List):
        for index, item in enumerate(node.elts[:-1]):
            if isinstance(item, ast.Constant) and item.value == '--max-steps':
                assert isinstance(node.elts[index + 1], ast.Constant) and node.elts[index + 1].value == '60'
                node.elts[index + 1] = ast.Constant('24'); _caps += 1
assert _caps == 1, 'Exact original maximum-call boundary required'
exec(compile(ast.fix_missing_locations(_call_tree), __file__, 'exec'), globals())


def build(args, binding):
    plan = c.load(PLAN)
    rows = {row['iteration']: row for row in plan['remaining_training_iterations']}
    c.require(args.iteration in rows and args.seed_base == rows[args.iteration]['seeds'][0],
        'Exact fresh six-seed updated iteration plan required')
    manifest = _task5_iteration_build(args, binding)
    manifest.update(maximum_calls=24, prespecified_remaining_iteration_plan=str(PLAN),
        prespecified_remaining_iteration_plan_sha256=c.sha(PLAN),
        first_actual_cycle_required_before_updated_generation=True)
    c.require(manifest['prespecified_six_seeds'] == rows[args.iteration]['seeds'], 'All six frozen seeds must match')
    return manifest


def bind_live(manifest, binding_path):
    # Reject a same-kind old-boot parent before its saved proof or any new generation.
    for name, parent_name in (('acting', 'resume_head_updated_acting_actor_parent_v3.py'),
        ('summary', 'resume_frozen_compactor_actor_parent_v2.py')):
        artifact = Path(manifest['binding'][name]['artifact_root'])
        actor_manifest = c.load(artifact / 'manifest.json')
        for path in (LAB / 'orchestration' / parent_name,
            LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'):
            c.require(actor_manifest['source_sha256'].get(str(path.relative_to(ROOT))) == c.sha(path),
                'Actual current-boot updated/frozen actor source and model receipt required')
    return _task5_iteration_bind(manifest, binding_path)


def source_pins():
    pins = _task5_iteration_pins()
    for path in (Path(__file__), PLAN, LAB / 'tests/test_fresh_grounded_K6_updated_task5_24_collector_v1.py'):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


_cli = copy.deepcopy(_task5_updated_source_v1._semantics_source_v2._cli)
_defaults = {'--id': 'FRESHHEADK6FASTAPI5ITER2', '--task': 'fastapi_14301', '--seed-base': 2026100490}
_changes = 0
for node in ast.walk(_cli):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in _defaults:
            for keyword in node.keywords:
                if keyword.arg == 'default': keyword.value = ast.Constant(_defaults[node.args[0].value]); _changes += 1
    if isinstance(node, ast.Dict):
        for index, key in enumerate(node.keys):
            if isinstance(key, ast.Constant) and key.value == 'max_steps':
                assert isinstance(node.values[index], ast.Constant) and node.values[index].value == 60
                node.values[index] = ast.Constant(24)
assert _changes == len(_defaults), 'Exact updated #5 CLI defaults required'
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-updated-ready']:
        print(json.dumps(cpu_updated_ready(json.load(sys.stdin))), flush=True)
    else:
        main()
