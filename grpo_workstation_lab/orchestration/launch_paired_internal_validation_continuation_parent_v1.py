"""ROOT-only continuation: saved 0/2, six unstarted fixed episodes, 7500s."""
import argparse
import ast
import copy
import inspect
import json
from pathlib import Path
from types import FunctionType
import launch_paired_internal_validation_parent_v2 as original
import launch_paired_internal_validation_parent_v1 as first_parent
import paired_internal_validation_continuation_common_v1 as v

c, parent, first = original.c, original.parent, original.first
ROOT, LAB = v.ROOT, v.LAB
ENTRY = LAB / 'adapters/paired_internal_validation_continuation_entry_v1.py'
PACKET = LAB / 'reports/paired_internal_validation_continuation_v1_CPU_candidate.json'
NEW_FILES = ('adapters/paired_internal_validation_exact8_cleanup_v1.py',
    'orchestration/root_recover_actual_paired_saved_attempts_v1.py',
    'adapters/paired_internal_validation_continuation_common_v1.py',
    'adapters/paired_internal_validation_continuation_capture_v1.py',
    'adapters/paired_internal_validation_continuation_entry_v1.py',
    'orchestration/launch_paired_internal_validation_continuation_parent_v1.py',
    'orchestration/paired_internal_validation_continuation_budget_v1.json',
    'tests/test_paired_internal_validation_continuation_v1.py')

_tree = ast.parse(inspect.getsource(first_parent.owner_window)); _changes = 0
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value == 9900: _node.value = v.TIMEOUT; _changes += 1
    elif isinstance(_node, ast.Constant) and isinstance(_node.value, str) and '9900s' in _node.value:
        _node.value = _node.value.replace('9900s', '7500s')
assert _changes == 2
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'),
    _window_namespace := {**first_parent.__dict__})
owner_window = _window_namespace['owner_window']
runtime_window = FunctionType(first_parent.runtime_window.__code__,
    {**first_parent.__dict__, 'owner_window': owner_window})
_base_bind = FunctionType(first_parent.bind_live.__code__,
    {**first_parent.__dict__, 'v': v, 'runtime_window': runtime_window})
bind_live = FunctionType(original.bind_live.__code__,
    {**original.bind_live.__globals__, '_original_bind_live_v2': _base_bind})


def source_pins():
    pins = dict(c.load(original.PACKET)['source_sha256'])
    pins[str(original.PACKET.relative_to(ROOT))] = c.sha(original.PACKET)
    for relative in NEW_FILES:
        path = LAB / relative; pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


def build(recovery):
    manifest = copy.deepcopy(v.old_manifest()); old = copy.deepcopy(manifest)
    manifest.update(id=v.ID, unit='grpo-lab-pairinternalfinalboot3b.service',
        command=['/usr/bin/env', 'CUDA_VISIBLE_DEVICES=', old['command'][2], str(ENTRY), '--manifest',
            str(LAB / 'experiments' / v.ID / 'manifest.json')],
        saved_attempt_indices=list(v.SAVED), remaining_attempt_indices=list(v.REMAINING),
        remaining_waves=[list(wave) for wave in v.REMAINING_WAVES], saved_attempt_recovery=recovery,
        original_failed_manifest={'path': str(v.OLD_MANIFEST), 'sha256': v.OLD_SHA},
        continuation_budget_amendment={'path': str(v.AMENDMENT_CONTINUATION), 'sha256': c.sha(v.AMENDMENT_CONTINUATION)})
    manifest.pop('source_sha256'); manifest.pop('actual_remaining_original_owner_windows')
    manifest['resource_request'].update(artifact_root=str(LAB / 'experiments' / v.ID), timeout_seconds=v.TIMEOUT)
    for row in manifest['episodes']: row['argv'][1] = str(v.CAPTURE)
    for index in v.REMAINING:
        c.require(not Path(manifest['episodes'][index]['output_directory']).exists(), 'No attempt retry or overwrite')
    return v.manifest_gate(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--recovery', type=Path); parser.add_argument('--recovery-sha')
    args = parser.parse_args()
    c.require((args.recovery is None) == (args.recovery_sha is None), 'Exact recovery path/SHA pair required')
    if args.recovery is None:
        c.require(not args.execute, 'ROOT actual saved recovery required')
        print(json.dumps({'status': 'CPU_dry_no_actions', 'saved': v.SAVED, 'remaining': v.REMAINING,
            'waves': v.REMAINING_WAVES, 'collector_seconds': v.TIMEOUT, 'episode_seconds': 2400,
            'serving_lifetime_extension': False, 'retry_count': 0})); return
    recovery = {'path': str(args.recovery.resolve()), 'sha256': args.recovery_sha}
    manifest = build(recovery)
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'manifest': manifest})); return
    packet = parent.parent.checked(PACKET, args.packet_sha or ''); pins = source_pins()
    c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['source_sha256'] == pins, 'Exact focused continuation CPU packet required')
    parent.parent.verify_pins(pins)
    pins.update(bind_live(manifest))
    pins[str(args.recovery.resolve().relative_to(ROOT))] = args.recovery_sha
    pins[str(v.OLD_MANIFEST.relative_to(ROOT))] = v.OLD_SHA
    for row in c.load(args.recovery)['saved_attempts']:
        pins[str(Path(row['result']['path']).relative_to(ROOT))] = row['result']['sha256']
    pins[str(PACKET.relative_to(ROOT))] = c.sha(PACKET)
    resources = parent.resource_preflight([manifest])
    services = {binding[name]['unit']: binding[name] for binding in manifest['policy_bindings'].values()
        for name in ('acting', 'summary')}
    manifest['actual_remaining_original_owner_windows'] = {unit: runtime_window(service) for unit, service in services.items()}
    owner = parent.launch(manifest, pins, resources,
        callback=lambda owned: original.original.apply_bounds(manifest, owned), allowed=[manifest['command'][2:]])
    print(json.dumps({'launched_once': True, 'collector_owner': owner, 'saved': v.SAVED,
        'remaining': v.REMAINING, 'planned_attempts': 8, 'retry_count': 0, 'optimizer_admission': False}))


if __name__ == '__main__': main()
