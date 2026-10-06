"""Root-only fresh #8 group with observed-workload bounds and corrected head actor."""
import ast
from types import FunctionType

import launch_fresh_grounded_K6_parent_v2 as _bounded_launcher_source_v3

for name, value in _bounded_launcher_source_v3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _bounded_launcher_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _bounded_launcher_source_v3.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

PACKET = LAB / 'reports/fresh_grounded_K6_collector_v3_CPU_candidate.json'
SEED_BASE = 2026100420
ACTOR = LAB / 'experiments/RESUMHEADACTING5090V2'
FINISH_SOURCE = LAB / 'adapters/native_current_head_scheduler_finish_v1.py'
CORRECTED_ACTOR_PACKET = LAB / 'reports/resume_head_acting_actor_parent_v2_CPU_dry_candidate.json'
CORRECTED_ACTOR_PACKET_SHA = 'c0e2121aba696ff047b9320b13a268631238379c3760f0667ce8ead0ef8ded50'
_bounded_build_v3 = build
_bounded_bind_live_v3 = bind_live
_bounded_source_pins_v3 = source_pins


def build(args, binding):
    c.require(args.episode_seconds == 3000 and args.parallel_attempts == 2,
        'Prespecified 3000s attempts and two independent Docker slots required')
    c.require(Path(binding['acting']['artifact_root']).resolve() == ACTOR
        and binding['acting']['unit'] == 'grpo-lab-resumheadacting5090v2.service'
        and binding['acting']['base_url'] == 'http://127.0.0.1:8036/v1',
        'Corrected new actor binding required; original failed actor is preserved')
    manifest = _bounded_build_v3(args, binding)
    req = manifest['resource_request']
    c.require(req['timeout_seconds'] == 9840 and req['host_ram_peak_gib_estimate'] == 20
        and req['cpu_threads'] == 6 and req['docker_slots'] == 2,
        'Exact prespecified collector resource/group bounds required')
    manifest.update(corrected_head_actor_required=True,
        original_failed_collection_preserved='FRESHHEADK6REQ8ITER2',
        timeout_attempts_assigned_rewards=False)
    return manifest


def bind_live(manifest, binding_path):
    pins = _bounded_bind_live_v3(manifest, binding_path)
    actor = manifest['binding']['acting']
    actor_manifest = c.load(ACTOR / 'manifest.json')
    source_key = str(FINISH_SOURCE.relative_to(ROOT))
    c.require(actor_manifest['id'] == ACTOR.name
        and actor_manifest['resource_request']['timeout_seconds'] == 12000
        and actor_manifest['source_sha256'].get(source_key) == c.sha(FINISH_SOURCE),
        'Corrected scheduler-finish source and bounded new actor required')
    for worker in actor['workers']:
        path = ACTOR / 'imports' / ('scheduler-finish-%d.json' % worker['pid'])
        installed = c.load(path)
        c.require(installed['event'] == 'scheduler_finish_wrapper_installed'
            and installed['pid'] == worker['pid']
            and installed['invocation_id'] == actor['original_service_owner']['invocation_id']
            and installed['actor_manifest_sha256'] == c.sha(ACTOR / 'manifest.json')
            and installed['source_sha256'] == actor_manifest['source_sha256']
            and installed['original_before'] == {'module': 'vllm30_v2_resident_hook_v5', 'name': 'before_request'}
            and installed['original_after'] == {'module': 'vllm30_v2_resident_hook_v5', 'name': 'after_request_finished'}
            and installed['admitted_request_finish_unchanged'] is True
            and installed['never_admitted_finish_density_qualified'] is False,
            'Every actual PP worker requires unchanged admitted finish and corrected scheduler-only cancel witness')
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return pins


def source_pins():
    pins = _bounded_source_pins_v3()
    c.require(c.sha(CORRECTED_ACTOR_PACKET) == CORRECTED_ACTOR_PACKET_SHA,
        'Sealed corrected actor source packet changed')
    for relative, digest in c.load(CORRECTED_ACTOR_PACKET)['source_sha256'].items():
        c.require(relative not in pins or pins[relative] == digest, 'Corrected actor shared source differs')
        pins[relative] = digest
    pins[str(CORRECTED_ACTOR_PACKET.relative_to(ROOT))] = CORRECTED_ACTOR_PACKET_SHA
    path = LAB / 'tests/test_fresh_grounded_K6_collector_v3.py'
    pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


_cli = copy.deepcopy(_bounded_launcher_source_v3._cli)
_defaults = {'--id': 'FRESHHEADK6REQ8ITER3', '--seed-base': SEED_BASE, '--iteration': 3,
             '--episode-seconds': 3000}
_changes = 0
for node in ast.walk(_cli):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in _defaults:
            for keyword in node.keywords:
                if keyword.arg == 'default':
                    keyword.value = ast.Constant(_defaults[node.args[0].value])
                    _changes += 1
                elif keyword.arg == 'choices' and node.args[0].value == '--episode-seconds':
                    keyword.value = ast.Tuple(elts=[ast.Constant(3000)], ctx=ast.Load())
if _changes != len(_defaults):
    raise ValueError('Pinned fresh-plan CLI defaults changed')
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
