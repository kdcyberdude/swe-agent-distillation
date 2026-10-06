"""ROOT-only prospective internal TEST84 after frozen BASE/P6 selection."""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import launch_paired_internal_validation_parent_v2 as original
import launch_paired_internal_validation_parent_v1 as build_source
import paired_internal_TEST84_common_v1 as v

c, first, parent = original.c, original.first, original.parent
ROOT, LAB = v.ROOT, v.LAB
argparse, copy, json, re, subprocess, time = (original.argparse, original.copy,
    original.json, original.re, original.subprocess, original.time)
ENTRY = LAB / 'adapters/paired_internal_TEST84_entry_v1.py'
RUNNER = LAB / 'adapters/paired_internal_TEST84_capture_v1.py'
PACKET = LAB / 'reports/paired_internal_TEST84_v1_CPU_candidate.json'
REVIEW_KIND = 'paired_internal_TEST84_v1_independent_source_review'
OLD_PACKET = LAB / 'reports/paired_internal_validation_model_path_v1_CPU_candidate.json'
OLD_PACKET_SHA = 'e98ac9557251f75a25548616a8b2e4bb6b82d2854d18cf3a0e45940ba62b0b9d'
NEW_FILES = ('adapters/paired_internal_TEST84_common_v1.py',
    'adapters/paired_internal_TEST84_capture_v1.py', 'adapters/paired_internal_TEST84_cleanup_v1.py',
    'adapters/paired_internal_TEST84_entry_v1.py', 'orchestration/launch_paired_internal_TEST84_parent_v1.py',
    'tests/test_paired_internal_TEST84_v1.py', 'reports/prospective_internal_TEST84_BASE_P6_plan_v1.json')
_generic_build = v.clone(original._generic_build, ENTRY=ENTRY, RUNNER=RUNNER,
    c=SimpleNamespace(**{**c.__dict__, 'train_task': v.validation_task}))
_tree = ast.parse(inspect.getsource(build_source.build))
_counts = {'namespace': 0, 'kind': 0, 'role': 0, 'flag': 0}
_substitutions = {r'PAIRINTERNALFINAL[A-Z0-9]{1,32}': (r'PAIRTEST84FINAL[A-Z0-9]{1,32}', 'namespace'),
    'paired_internal_validation_v1': (v.KIND, 'kind'), 'validation': ('test', 'role')}
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str) and _node.value in _substitutions:
        _node.value, _key = _substitutions[_node.value]; _counts[_key] += 1
    if isinstance(_node, ast.keyword) and _node.arg == 'validation_only':
        _node.arg = 'test_only'; _counts['flag'] += 1
assert _counts == {'namespace': 1, 'kind': 1, 'role': 1, 'flag': 1}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
_build = build


def build(args, bundle):
    manifest = _build(args, bundle)
    manifest.update(independent_validator_review=args.validator_review,
        validation_only=False, prospective_internal_test=True,
        validation_selection_frozen=v.plan_gate()['validation_selection_freeze'], test_outcomes_for_training=False)
    return manifest


normalized_serving_argv = original.normalized_serving_argv
owner_window = original.owner_window
runtime_window = original.runtime_window
_bind_live = v.clone(build_source.bind_live, v=v, runtime_window=runtime_window)


def bind_live(manifest):
    first.review_gate(manifest['independent_validator_review'], REVIEW_KIND, PACKET)
    return {**_bind_live(manifest), **first.pinned(manifest['independent_validator_review'])}


def source_pins():
    c.require(c.sha(OLD_PACKET) == OLD_PACKET_SHA, 'Reviewed original paired source packet changed')
    pins = dict(c.load(OLD_PACKET)['source_sha256'])
    pins[str(OLD_PACKET.relative_to(ROOT))] = OLD_PACKET_SHA
    # Old payload pins are copied; only ROOT's unchanged verify_pins reads them.
    for relative in NEW_FILES:
        path = LAB / relative
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    for relative, digest in v.plan_gate()['source_sha256'].items():
        c.require(relative not in pins or pins[relative] == digest, 'Frozen selection source differs')
        pins[relative] = digest
    return dict(sorted(pins.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--id', default='PAIRTEST84FINALBOOT3A'); parser.add_argument('--bindings', type=Path)
    for name in ('completion', 'first-cycle', 'validator-review'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    for name in ('completion', 'first_cycle', 'validator_review'):
        path, digest = getattr(args, name), getattr(args, name + '_sha')
        c.require((path is None) == (digest is None), 'Explicit proof path/SHA must be paired')
        setattr(args, name, None if path is None else {'path': str(path.resolve()), 'sha256': digest})
    v.plan_gate()
    if args.bindings is None:
        c.require(not args.execute, 'Actual BASE/P6 bindings required before any live gate')
        print(json.dumps({'status': 'CPU_dry_no_actions', 'tasks': v.TASKS, 'seeds': v.SEEDS,
            'attempts': 4, 'waves': v.WAVES, 'partition': 'test', 'launch_performed': False,
            'optimizer_admission': False})); return
    manifest = build(args, c.load(args.bindings))
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'manifest': manifest})); return
    c.require(all(getattr(args, name) is not None for name in ('completion', 'first_cycle', 'validator_review')),
        'Actual final training, first-cycle and independent TEST source receipts required')
    packet = parent.parent.checked(PACKET, args.packet_sha or '')
    pins = source_pins()
    c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['source_sha256'] == pins, 'Exact passing CPU TEST source packet required')
    parent.parent.verify_pins(pins)
    pins.update(bind_live(manifest)); pins[str(args.bindings.resolve().relative_to(ROOT))] = c.sha(args.bindings)
    pins[str(PACKET.relative_to(ROOT))] = c.sha(PACKET)
    resources = parent.resource_preflight([manifest])
    services = {binding[name]['unit']: binding[name] for binding in manifest['policy_bindings'].values()
        for name in ('acting', 'summary')}
    manifest['actual_remaining_original_owner_windows'] = {unit: runtime_window(service) for unit, service in services.items()}
    owner = parent.launch(manifest, pins, resources,
        callback=lambda owned: original.original.apply_bounds(manifest, owned), allowed=[manifest['command'][2:]])
    print(json.dumps({'launched_once': True, 'collector_owner': owner, 'planned_attempts': 4,
        'test_only': True, 'optimizer_admission': False}))

if __name__ == '__main__': main()
