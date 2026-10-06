"""Root-only fixed #8 fresh K6 plan with independent head and early compaction."""
import ast
import inspect
from types import FunctionType

import launch_fresh_grounded_K6_parent_v1 as _head_launcher_source_v2

for name, value in _head_launcher_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _head_launcher_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _head_launcher_source_v2.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

import native_current_head_capture_v1 as head

PACKET = LAB / 'reports/fresh_grounded_K6_collector_v2_CPU_candidate.json'
ENTRY = LAB / 'adapters/fresh_grounded_K6_group_entry_v2.py'
SEED_BASE = 2026100410
TASK = 'requests_7505'
_original_build_v2 = build
_original_bind_live_v2 = bind_live


def build(args, binding):
    c.require(args.task == TASK and args.seed_base == SEED_BASE
        and c.train_task(TASK)[0] == 8, 'Fixed canonical #8 and six prespecified new seeds required')
    c.require(binding['policy']['version'] == 'base', 'Updated head actor requires actual all3PP adapter proof')
    manifest = _original_build_v2(args, binding)
    for row in manifest['episodes']:
        argv = row['argv']
        c.require(argv[argv.index('--compaction-threshold') + 1] == '24576', 'Pinned compaction argv changed')
        argv[argv.index('--compaction-threshold') + 1] = '8192'
    manifest.update(compaction_threshold=8192, current_density_basis=head.BASIS,
        current_head_capture_required=True, policy_unchanged_single_update_required=True,
        prespecified_six_seeds=list(range(SEED_BASE, SEED_BASE + 6)))
    return manifest


def bind_live(manifest, binding_path):
    pins = _original_bind_live_v2(manifest, binding_path)
    actor = manifest['binding']['acting']
    artifact = Path(actor['artifact_root'])
    actor_manifest = c.load(artifact / 'manifest.json')
    expected = {'enabled': True, 'density_basis': head.BASIS, 'policy_version': 'base',
        'policy_alias': c.MODEL, 'policy_checkpoint': manifest['binding']['policy']['checkpoint'],
        'base_checkpoint_sha256': c.MODEL_SHA256, 'single_update_only': True, 'combined_token_ceiling': 32768}
    c.require(actor_manifest.get('current_head_capture') == expected, 'Actual ordinary independent current-head actor required')
    last = next(worker for worker in actor['workers'] if worker['pp_rank'] == 2)
    path = artifact / 'imports' / ('current-head-%d.json' % last['pid'])
    installed = c.load(path)
    c.require(installed['pid'] == last['pid'] and installed['invocation_id'] == actor['original_service_owner']['invocation_id']
        and installed['manifest_sha256'] == c.sha(artifact / 'manifest.json')
        and installed['source_sha256'] == actor_manifest['source_sha256']
        and installed['density_basis'] == head.BASIS and installed['policy_unchanged_single_update_required'] is True
        and installed['trace_replay_enabled'] is False, 'Actual independent current-head install witness required')
    pins[str(path.relative_to(ROOT))] = c.sha(path)
    return pins


def source_pins():
    pins = _head_launcher_source_v2.source_pins()
    pending = [Path(__file__), ENTRY, Path(head.__file__), LAB / 'tests/test_fresh_grounded_K6_collector_v2.py']
    directories = (LAB / 'adapters', LAB / 'orchestration', LAB / 'tests', ROOT / 'benchmarks')
    seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        pins[str(path.relative_to(ROOT))] = c.sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                for directory in directories:
                    candidate = directory / (name.split('.')[0] + '.py')
                    if candidate.is_file():
                        pending.append(candidate)
                        break
    return dict(sorted(pins.items()))


_cli = ast.parse(inspect.getsource(_head_launcher_source_v2.main))
_defaults = {'--id': 'FRESHHEADK6REQ8ITER2', '--task': TASK, '--seed-base': SEED_BASE, '--iteration': 2}
_changes = 0
for node in ast.walk(_cli):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in _defaults:
            for keyword in node.keywords:
                if keyword.arg == 'default':
                    keyword.value = ast.Constant(_defaults[node.args[0].value])
                    _changes += 1
if _changes != len(_defaults):
    raise ValueError('Pinned fixed-plan CLI defaults changed')
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
