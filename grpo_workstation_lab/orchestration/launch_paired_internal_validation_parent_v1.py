"""ROOT-only, fixed eight-attempt internal pair after actual six-iteration training."""
import argparse
import copy
import json
import re
import subprocess
import time
from pathlib import Path
from types import FunctionType, SimpleNamespace

import launch_fresh_grounded_K6_parent_v1 as original
import launch_postupdate27_parallel_parent_v1 as parent
import paired_internal_validation_common_v1 as v
import native_current_policy_geometry_dispatch_v1 as c
import single5090_native_K6_launch_chain_gate_v1 as first
from quality_warm_actor_parent_v1 import duration_seconds

ROOT, LAB = v.ROOT, v.LAB
ENTRY = LAB / 'adapters/paired_internal_validation_entry_v1.py'
RUNNER = LAB / 'adapters/paired_internal_validation_capture_v1.py'
PACKET = LAB / 'reports/paired_internal_validation_v1_CPU_launch_candidate.json'
_generic_build = FunctionType(original.build.__code__, {**original.__dict__, 'ENTRY': ENTRY, 'RUNNER': RUNNER,
    'c': SimpleNamespace(**{**c.__dict__, 'train_task': v.validation_task})}, original.build.__name__)


def build(args, bundle):
    v.plan_gate()
    c.require(re.fullmatch(r'PAIRINTERNALFINAL[A-Z0-9]{1,32}', args.id) is not None, 'Fresh paired namespace required')
    v.paired_bindings(bundle['policy_bindings'])
    c.require(set(bundle['native_qualifications']) == set(v.ARMS), 'Saved actual native qualification for each arm required')
    episodes, manifest = [], None
    for index, (number, instance, seed, arm) in enumerate(v.expected_order()):
        local = SimpleNamespace(id=args.id, task=instance, seed_base=seed, iteration=0,
            parallel_attempts=2, episode_seconds=2400, model_receipt=first.MODEL_RECEIPT)
        candidate = _generic_build(local, bundle['policy_bindings'][arm])
        if manifest is None: manifest = candidate
        row = candidate['episodes'][0]
        output = LAB / 'experiments' / args.id / 'group' / ('attempt_%02d_%s_seed_%d' % (index, instance, seed))
        row.update(attempt_index=index, task_number=number, arm=arm, output_directory=str(output),
            legacy_development_exposure_preserved=v.validation_task(instance)[1])
        argv = row['argv']
        for flag, value in (('--output-dir', str(output)), ('--max-steps', '24'), ('--compaction-threshold', '8192')):
            argv[argv.index(flag) + 1] = value
        episodes.append(row)
    manifest.pop('binding'); manifest.pop('task_number'); manifest.pop('instance_id'); manifest.pop('iteration')
    manifest.update(kind='paired_internal_validation_v1', partition='validation', validation_only=True,
        policy_bindings=copy.deepcopy(bundle['policy_bindings']), native_qualifications=copy.deepcopy(bundle['native_qualifications']),
        episodes=episodes, maximum_calls=24, compaction_threshold=8192, retry_count=0,
        actual_six_iteration_completion=args.completion, first_actual_cycle=args.first_cycle,
        prespecified_plan={'path': str(v.PLAN), 'sha256': v.PLAN_SHA},
        selected_metadata_adjudication={'path': str(v.ADJUDICATION), 'sha256': c.sha(v.ADJUDICATION)},
        budget_amendment={'path': str(v.AMENDMENT), 'sha256': c.sha(v.AMENDMENT)},
        internal_holdout_only=True, canonical_matched_policy_qualified=False,
        quality_improvement_verified=False, wholecycle_50percent_elapsed_claim=False)
    manifest['resource_request']['timeout_seconds'] = 9900
    manifest['resource_request']['uses_live_services'] = sorted({binding[name]['unit']
        for binding in bundle['policy_bindings'].values() for name in ('acting', 'summary')})
    return v.manifest_gate(manifest)


def normalized_serving_argv(argv):
    result, index = [], 0
    while index < len(argv):
        if argv[index] in ('--host', '--port', '--served-model-name', '--lora-modules'):
            c.require(index + 1 < len(argv), 'Malformed actual serving option')
            index += 2
        else:
            result.append(argv[index]); index += 1
    return result


def owner_window(owner, props, now):
    c.require(props['ActiveState'] == 'active' and int(props['MainPID']) == owner['main_pid']
        and props['InvocationID'] == owner['invocation_id'] and props['ControlGroup'] == owner['control_group'],
        'Original service epoch changed during remaining-window check')
    maximum = duration_seconds(props['RuntimeMaxUSec'])
    elapsed = now - int(props['ActiveEnterTimestampMonotonic']) / 1e6
    c.require(0 <= elapsed and maximum <= 12000 and maximum - elapsed >= 9900,
        'Reviewed finite original service must have at least 9900s remaining after qualification')
    return {'original_owner': owner, 'actual_properties': props, 'actual_runtime_max_seconds': maximum,
        'remaining_seconds': maximum - elapsed, 'required_remaining_seconds': 9900, 'runtime_property_changed': False}


def runtime_window(service):
    owner = service['original_service_owner']
    output = subprocess.check_output(['systemctl', '--user', 'show', owner['unit'], '-p', 'ActiveState', '-p', 'MainPID',
        '-p', 'InvocationID', '-p', 'ControlGroup', '-p', 'RuntimeMaxUSec', '-p', 'ActiveEnterTimestampMonotonic'], text=True, timeout=8)
    return owner_window(owner, dict(line.split('=', 1) for line in output.splitlines()), time.monotonic())


def bind_live(manifest):
    first.current_model(); first.first_cycle_gate(manifest['first_actual_cycle'])
    v.completion_gate(manifest['actual_six_iteration_completion'], manifest['policy_bindings'][v.ARMS[1]])
    hardware = c.load(LAB / 'inventory/hardware.json')['gpus']
    by_uuid = {row['uuid']: row for row in hardware}
    configurations, device_sets, hardware_classes = [], [], []
    pins = {}
    for arm, binding in manifest['policy_bindings'].items():
        c.require(binding['current_checkpoint_full_hash_and_identity'] == first.current_model(), 'Exact current-boot model receipt required')
        v.strict_saved_qualification(binding, manifest['native_qualifications'][arm])
        for name in ('acting', 'summary'):
            c.service_gate(binding, name)
            for filename in ('manifest.json', 'server_config.json', 'parent_owned_v1.json'):
                path = Path(binding[name]['artifact_root']) / filename
                pins[str(path.relative_to(ROOT))] = c.sha(path)
        actor = c.load(Path(binding['acting']['artifact_root']) / 'manifest.json')
        for relative, digest in actor['source_sha256'].items():
            c.require(c.sha(ROOT / relative) == digest, 'Actual acting source changed')
            c.require(relative not in pins or pins[relative] == digest, 'Paired acting sources conflict')
            pins[relative] = digest
        config = c.load(Path(binding['acting']['artifact_root']) / 'server_config.json')
        configurations.append(normalized_serving_argv(config['argv']))
        uuids = actor['resource_request']['gpu_uuids']; device_sets.append(set(uuids))
        c.require(uuids and all(by_uuid[uuid]['lab_allocatable'] is True and by_uuid[uuid]['index'] in range(6) for uuid in uuids),
            'Only actual reviewed lab GPU UUIDs0..5 admitted')
        hardware_classes.append([(by_uuid[uuid]['name'], by_uuid[uuid]['memory_total_mib']) for uuid in uuids])
        for _, instance in v.TASKS:
            path = ROOT / 'data/snapshots' / (instance + '.tgz')
            pins[str(path.relative_to(ROOT))] = c.sha(path)
    c.require(configurations[0] == configurations[1] and hardware_classes[0] == hardware_classes[1]
        and not device_sets[0] & device_sets[1], 'Matched actual numeric controls and hardware class; disjoint actor GPUs required')
    frozen_service = manifest['policy_bindings'][v.ARMS[0]]['summary']
    frozen = c.load(Path(frozen_service['artifact_root']) / 'manifest.json')
    frozen_argv = c.load(Path(frozen_service['artifact_root']) / 'server_config.json')['argv']
    c.require(frozen['actor_manifest_kind'] == 'resum_frozen_compactor_actor_v1' and frozen['frozen_policy'] is True
        and frozen['current_head_capture_enabled'] is False and 'current_head_capture' not in frozen
        and '--lora-modules' not in frozen_argv
        and frozen['source_sha256'].get(str(first.MODEL_RECEIPT.relative_to(ROOT))) == first.MODEL_RECEIPT_SHA,
        'Original current-boot adapter-free frozen compactor required')
    for relative, digest in frozen['source_sha256'].items():
        c.require(c.sha(ROOT / relative) == digest, 'Frozen compactor source changed')
        pins[relative] = digest
    # Read remaining windows only AFTER every saved native/final-checkpoint gate.
    services = {binding[name]['unit']: binding[name] for binding in manifest['policy_bindings'].values() for name in ('acting', 'summary')}
    manifest['actual_remaining_original_owner_windows'] = {unit: runtime_window(service) for unit, service in services.items()}
    for spec in (manifest['actual_six_iteration_completion'], manifest['first_actual_cycle']):
        pins[str(Path(spec['path']).relative_to(ROOT))] = spec['sha256']
    return pins


def source_pins():
    bound = FunctionType(original.source_pins.__code__, {**original.__dict__, '__file__': __file__, 'ENTRY': ENTRY, 'RUNNER': RUNNER})
    pins = bound()
    # Reuse the exact reviewed V6 producer/learner closure for final exports.
    packet_path = v.exports.gate.PACKET
    c.require(c.sha(packet_path) == 'ec12b347d08db3b9b7391ec87240f9958cd324829957aa0d4aab4c0f62dbcf4c', 'Frozen V6 packet changed')
    for relative, digest in {**c.load(packet_path)['source_sha256'], **c.load(v.ADJUDICATION)['source_sha256']}.items():
        c.require(relative not in pins or pins[relative] == digest, 'Shared frozen source differs')
        c.require(c.sha(ROOT / relative) == digest, 'Reused reviewed source changed')
        pins[relative] = digest
    pins[str(packet_path.relative_to(ROOT))] = c.sha(packet_path)
    for path in (v.PLAN, v.TRAIN_PLAN, v.ADJUDICATION, v.AMENDMENT,
        LAB / 'orchestration/paired_internal_validation_launch_inputs_v1.json', LAB / 'tests/test_paired_internal_validation_v1.py', first.MODEL_RECEIPT):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--id', default='PAIRINTERNALFINALBOOT3')
    parser.add_argument('--bindings', type=Path)
    for name in ('completion', 'first-cycle'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    for name in ('completion', 'first_cycle'):
        path, digest = getattr(args, name), getattr(args, name + '_sha')
        c.require((path is None) == (digest is None), 'Explicit real proof path/SHA must be paired')
        setattr(args, name, None if path is None else {'path': str(path.resolve()), 'sha256': digest})
    v.plan_gate()
    if args.bindings is None:
        c.require(not args.execute, 'Actual BASE/final bindings and completion proof required')
        print(json.dumps({'status': 'CPU_dry_pending_actual_final_six_iteration_export_and_both_native_owners',
            'tasks': v.TASKS, 'seeds': v.SEEDS, 'attempts': 8, 'waves': v.WAVES,
            'episode_timeout_seconds': 2400, 'collector_timeout_seconds': 9900,
            'launch_performed': False, 'optimizer_admission': False})); return
    manifest = build(args, c.load(args.bindings))
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'manifest': manifest})); return
    c.require(args.completion is not None and args.first_cycle is not None, 'Actual final training and first-cycle receipts required')
    packet = parent.parent.checked(PACKET, args.packet_sha or '')
    pins = source_pins()
    c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['source_sha256'] == pins, 'Exact passing CPU launch packet required')
    parent.parent.verify_pins(pins)
    pins.update(bind_live(manifest)); pins[str(args.bindings.resolve().relative_to(ROOT))] = c.sha(args.bindings)
    pins[str(PACKET.relative_to(ROOT))] = c.sha(PACKET)
    resources = parent.resource_preflight([manifest])
    # Preflight can take time; preserve the same original windows at admission.
    services = {binding[name]['unit']: binding[name] for binding in manifest['policy_bindings'].values() for name in ('acting', 'summary')}
    manifest['actual_remaining_original_owner_windows'] = {unit: runtime_window(service) for unit, service in services.items()}
    owner = parent.launch(manifest, pins, resources, callback=lambda owned: original.apply_bounds(manifest, owned),
        allowed=[manifest['command'][2:]])
    print(json.dumps({'launched_once': True, 'collector_owner': owner, 'planned_attempts': 8, 'optimizer_admission': False}))


if __name__ == '__main__': main()
