"""ROOT-only additive profile namespace repair; original bounded controls."""
import launch_V8_global8767_profile_parent_v1 as source_global_parent
import V8_global8767_profile_component_v2 as repaired

globals().update({name: value for name, value in vars(source_global_parent).items() if not name.startswith('__')})
probe = repaired
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/V8_global8767_profile_v2_CPU_candidate.json'
REUSED_PROFILE_PACKET = source_global_parent.PACKET
REUSED_PROFILE_CHECK = LAB / 'reports/V8_global8767_profile_v1_ROOT_source_check.json'
for _name, _value in tuple(vars(source_global_parent).items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(source_global_parent):
        globals()[_name] = FunctionType(_value.__code__, globals(), _value.__name__,
                                       _value.__defaults__, _value.__closure__)
live_preflight = repaired.retained(source_global_parent.live_preflight, {'O': OUT})
root_source_check = FunctionType(source_global_parent.root_source_check.__code__.replace(co_consts=tuple(
    value.replace('V8_global8767_profile_v1_ROOT_source_check', 'V8_global8767_profile_v2_ROOT_source_check')
    if isinstance(value, str) else value for value in source_global_parent.root_source_check.__code__.co_consts)), globals())


def build(packet_sha=None):
    packet, reused, review = map(controls.load, (PACKET, REUSED_PROFILE_PACKET, REUSED_PROFILE_CHECK))
    controls.require(packet_sha is None or p.sha(PACKET) == packet_sha, 'Exact additive CPU packet SHA required')
    controls.require(packet['kind'] == 'V8_global8767_profile_v2_CPU_candidate'
        and packet['CPU_tests_passed'] >= 6 and packet['CUDA_initialized'] is False,
        'Focused namespace regression CPU checks required')
    controls.require(packet['reused_profile_packet'] == {'path': str(REUSED_PROFILE_PACKET), 'sha256': p.sha(REUSED_PROFILE_PACKET)}
        and packet['reused_profile_ROOT_source_check'] == {'path': str(REUSED_PROFILE_CHECK), 'sha256': p.sha(REUSED_PROFILE_CHECK)}
        and review['root_source_second_look'] is True and review['status'] == 'pass_CPU_source_scope_only'
        and review['source_sha256'] == reused['source_sha256']
        and review['reviewed_packet'] == packet['reused_profile_packet']
        and all(packet['source_sha256'].get(key) == value for key, value in reused['source_sha256'].items()),
        'Unchanged original profiler source review required')
    controls.require(p.sha(CONFIG) == packet['config_sha256'], 'Frozen successor profile config changed')
    manifest, _ = probe.preflight(CONFIG)
    controls.require(manifest['source_sha256'] == packet['execution_source_sha256'], 'Exact successor execution pins required')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): p.sha(path) for path in (PACKET, CONFIG)})
    return manifest


if __name__ == '__main__': main()
