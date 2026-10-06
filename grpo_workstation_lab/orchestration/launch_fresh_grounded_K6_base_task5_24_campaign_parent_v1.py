"""Prespecified BASE campaign iterations until a genuine nonzero export exists."""
import ast
import copy
from types import FunctionType

import launch_fresh_grounded_K6_task5_24_parent_v2 as _base_campaign_source_v1

for name, value in _base_campaign_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _base_campaign_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _base_campaign_source_v1.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

PACKET = LAB / 'reports/fresh_grounded_K6_base_task5_24_campaign_v1_CPU_candidate.json'
PLAN = LAB / 'orchestration/prespecified_fastapi14301_updated_K6_task5_24_plan_v1.json'
PLAN_SHA = '5da41daac039e8618b5f1310cd4c9ed98a03dc18e3757724982e820f7bfc03cf'
_base_campaign_build = build
_base_campaign_bind = bind_live
_base_campaign_pins = source_pins


def iteration_plan():
    c.require(c.sha(PLAN) == PLAN_SHA, 'Frozen six-iteration campaign seed plan changed')
    plan = c.load(PLAN)
    return {1: plan['first_training_iteration'], **{row['iteration']: row for row in plan['remaining_training_iterations']}}


def collection_id(iteration):
    return iteration_plan()[1]['collection_id'] if iteration == 1 else 'FRESHHEADK6FASTAPI5ITER%d' % iteration


def build(args, binding):
    global SEED_BASE
    plan = iteration_plan()
    c.require(type(args.iteration) is int and args.iteration in plan
        and args.seed_base == plan[args.iteration]['seeds'][0]
        and args.id == collection_id(args.iteration), 'Exact BASE campaign iteration, fresh ID and ordered seed plan required')
    # Retain the inherited fixed-seed guard, now bound to this frozen iteration.
    SEED_BASE = args.seed_base
    manifest = _base_campaign_build(args, binding)
    c.require(manifest['prespecified_six_seeds'] == plan[args.iteration]['seeds'], 'Every original frozen seed must match')
    manifest.update(training_iteration=args.iteration, optimizer_updates_counted_separately=True,
        expected_optimizer_updates=0, zero_variance_iteration_preserves_policy_checkpoint=True,
        prespecified_remaining_iteration_plan=str(PLAN), prespecified_remaining_iteration_plan_sha256=PLAN_SHA)
    return manifest


def previous_base_iteration(manifest):
    """Require actual immediately preceding uniform BASE captures; no fabricated step."""
    iteration = manifest['training_iteration']
    if iteration == 1:
        return {}
    previous = LAB / 'experiments' / collection_id(iteration - 1)
    paths = (previous / 'manifest.json', previous / 'result.json')
    prior, result = (c.load(path) for path in paths)
    c.require(prior['id'] == previous.name and prior['iteration'] == iteration - 1
        and prior['instance_id'] == manifest['instance_id'] and prior['task_number'] == 5
        and prior['binding']['policy'] == manifest['binding']['policy']
        and prior['binding']['policy']['version'] == 'base'
        and [row['seed'] for row in prior['episodes']] == iteration_plan()[iteration - 1]['seeds'],
        'Immediately preceding original BASE campaign iteration required')
    episodes = result['episodes']
    c.require(result['status'] == 'complete_capture' and result['iteration'] == iteration - 1
        and result['planned_attempts'] == result['terminal_attempts'] == len(episodes) == 6
        and result['retry_count'] == 0 and [row['rollout_index'] for row in episodes] == list(range(6))
        and all(row['status'] == 'complete' and type(row['reward']) is int and row['reward'] in (0, 1)
            and type(row['resolved']) is bool and row['reward'] == int(row['resolved']) for row in episodes)
        and len({row['reward'] for row in episodes}) == 1,
        'Complete genuine zero-variance prior BASE group required; mixed or incomplete groups cannot advance this route')
    pins = {str(path.relative_to(ROOT)): c.sha(path) for path in paths}
    for planned, episode in zip(prior['episodes'], episodes):
        link = episode['original_terminal_receipt']
        path = Path(link['path']).resolve()
        c.require(episode['seed'] == planned['seed']
            and path == Path(planned['output_directory']) / 'result.json'
            and path.is_relative_to(previous) and c.sha(path) == link['sha256'],
            'Original prior seed and terminal provenance changed')
        raw = c.load(path)
        c.require(raw['status'] == 'complete' and raw['policy_version'] == 'base'
            and raw['sampling']['seed'] == planned['seed']
            and raw['verification']['resolved'] is episode['resolved']
            and raw['grader_version'] == episode['grader_version'] and raw['grader_image_id'] == episode['grader_image_id'],
            'Original independently graded prior BASE reward changed')
        pins[str(path.relative_to(ROOT))] = link['sha256']
    return pins


def bind_live(manifest, binding_path):
    pins = previous_base_iteration(manifest)
    pins.update(_base_campaign_bind(manifest, binding_path))
    return pins


def source_pins():
    pins = _base_campaign_pins()
    iteration_plan()
    for path in (Path(__file__), PLAN, LAB / 'tests/test_fresh_grounded_K6_base_task5_24_campaign_v1.py'):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


_cli = copy.deepcopy(_base_campaign_source_v1._cli)
_defaults = {'--id': 'FRESHHEADK6FASTAPI5ITER2', '--iteration': 2, '--seed-base': 2026100490}
_changes = 0
for node in ast.walk(_cli):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in _defaults:
            for keyword in node.keywords:
                if keyword.arg == 'default': keyword.value = ast.Constant(_defaults[node.args[0].value]); _changes += 1
assert _changes == len(_defaults), 'Exact BASE campaign CLI defaults required'
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
