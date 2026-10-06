"""Fresh BASE #5 fallback on exact restarted base-head and frozen namespaces."""
import ast
import copy
import re
from types import FunctionType

import launch_fresh_grounded_K6_task5_24_parent_v1 as _task5_namespace_source_v2

for name, value in _task5_namespace_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _task5_namespace_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _task5_namespace_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

PACKET = LAB / 'reports/fresh_grounded_K6_task5_24_collector_v2_CPU_candidate.json'
BASE_ACTOR_PACKET = LAB / 'reports/resume_head_acting_actor_parent_v3_CPU_source_candidate.json'
BASE_ACTOR_PACKET_SHA = '252f2e8a204b99efe5e41dc245975a9855afc801aa7b89c300ace41a27ce42d6'
FROZEN_ACTOR_PACKET = LAB / 'reports/resume_frozen_compactor_actor_parent_v2_current_boot_focused_CPU_candidate.json'
FROZEN_ACTOR_PACKET_SHA = '62695c0826485000a653880e3a2e210fe9bd0a83c736b0b107668a94d68d0acd'


def build(args, binding):
    c.require(args.episode_seconds == 3000 and args.parallel_attempts == 2,
        'Prespecified 3000s attempts and two independent Docker slots required')
    for name, prefix in (('acting', 'RESUMHEADBASE'), ('summary', 'RESUMFROZEN')):
        service = binding[name]
        artifact = Path(service['artifact_root']).resolve()
        c.require(artifact.parent == LAB / 'experiments'
            and re.fullmatch(prefix + r'[A-Z0-9]{1,48}', artifact.name)
            and service['unit'] == 'grpo-lab-' + artifact.name.lower() + '.service',
            'Exact fresh base-head and frozen root namespace required')
    manifest = _bounded_build_v3(args, binding)
    req = manifest['resource_request']
    c.require(req['timeout_seconds'] == 9840 and req['host_ram_peak_gib_estimate'] == 20
        and req['cpu_threads'] == 6 and req['docker_slots'] == 2,
        'Exact prespecified collector resource/group bounds required')
    manifest.update(maximum_calls=24, corrected_head_actor_required=True,
        conditional_fallback_if_no_qualified_mixed_current_group=True,
        fallback_reason='Match actual legacy #5/2048-output/24-call baseline; move only compaction to8192.',
        original_current_group_preserved='FRESHHEADK6REQ8ITER3',
        original_failed_collection_preserved='FRESHHEADK6REQ8ITER2',
        six_new_attempts_no_existing_group_reuse=True, rewards_prespecified_or_targeted=False,
        timeout_attempts_assigned_rewards=False,
        original_actor_artifact_preserved='RESUMHEADACTING5090V2')
    return manifest


def bind_live(manifest, binding_path):
    pins = _bounded_bind_live_v3(manifest, binding_path)
    for name, kind in (('acting', 'resum_native_current_head_base_actor_v3'),
        ('summary', 'resum_frozen_compactor_actor_v1')):
        service = manifest['binding'][name]
        artifact = Path(service['artifact_root'])
        actor_manifest = c.load(artifact / 'manifest.json')
        c.require(actor_manifest['id'] == artifact.name
            and actor_manifest['actor_manifest_kind'] == kind
            and actor_manifest['resource_request']['timeout_seconds'] == 12000,
            'Exact restarted actor manifest and unchanged resource ceiling required')
        if name == 'summary':
            for path in (LAB / 'orchestration/resume_frozen_compactor_actor_parent_v2.py',
                LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'):
                c.require(actor_manifest['source_sha256'].get(str(path.relative_to(ROOT))) == c.sha(path),
                    'Actual current-boot frozen source and model receipt required')
    actor = manifest['binding']['acting']
    artifact = Path(actor['artifact_root'])
    actor_manifest = c.load(artifact / 'manifest.json')
    c.require(actor_manifest['source_sha256'].get(str(FINISH_SOURCE.relative_to(ROOT))) == c.sha(FINISH_SOURCE),
        'Unchanged corrected scheduler finish source required')
    for worker in actor['workers']:
        path = artifact / 'imports' / ('scheduler-finish-%d.json' % worker['pid'])
        installed = c.load(path)
        c.require(installed['event'] == 'scheduler_finish_wrapper_installed'
            and installed['pid'] == worker['pid']
            and installed['invocation_id'] == actor['original_service_owner']['invocation_id']
            and installed['actor_manifest_sha256'] == c.sha(artifact / 'manifest.json')
            and installed['source_sha256'] == actor_manifest['source_sha256']
            and installed['original_before'] == {'module': 'vllm30_v2_resident_hook_v5', 'name': 'before_request'}
            and installed['original_after'] == {'module': 'vllm30_v2_resident_hook_v5', 'name': 'after_request_finished'}
            and installed['admitted_request_finish_unchanged'] is True
            and installed['never_admitted_finish_density_qualified'] is False,
            'Every actual PP worker requires corrected scheduler-only cancellation witness')
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return pins


def source_pins():
    pins = _task5_pins_v1()
    for packet, digest in ((BASE_ACTOR_PACKET, BASE_ACTOR_PACKET_SHA), (FROZEN_ACTOR_PACKET, FROZEN_ACTOR_PACKET_SHA)):
        c.require(c.sha(packet) == digest, 'Sealed restarted actor packet changed')
        for relative, source_digest in c.load(packet)['source_sha256'].items():
            c.require(relative not in pins or pins[relative] == source_digest, 'Restarted actor shared source differs')
            pins[relative] = source_digest
    for path in (Path(__file__), BASE_ACTOR_PACKET, FROZEN_ACTOR_PACKET,
        LAB / 'tests/test_fresh_grounded_K6_task5_24_collector_v2.py'):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


_cli = copy.deepcopy(_task5_namespace_source_v2._cli)
_changes = 0
for node in ast.walk(_cli):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == '--id':
            for keyword in node.keywords:
                if keyword.arg == 'default':
                    keyword.value = ast.Constant('FRESHHEADK6FASTAPI5BOOT3'); _changes += 1
assert _changes == 1, 'Exact fresh collector default ID boundary required'
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
