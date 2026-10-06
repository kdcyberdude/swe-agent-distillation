"""ROOT-only local attention profiler; default dry and no attachment to training."""
import launch_V8_global8767_profile_parent_v1 as old
import V8_local8767_profile_component_v1 as local_probe

globals().update({name: value for name, value in vars(old).items() if not name.startswith('__')})
probe = local_probe
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/V8_local8767_profile_v1_CPU_candidate.json'
REUSED_PROFILE_PACKET = old.PACKET
REUSED_PROFILE_CHECK = LAB / 'reports/V8_global8767_profile_v1_ROOT_source_check.json'
for _name, _value in tuple(vars(old).items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(old):
        globals()[_name] = FunctionType(_value.__code__, globals(), _value.__name__,
            _value.__defaults__, _value.__closure__)
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})
_build = FunctionType(old.build.__code__.replace(co_consts=tuple(
    'V8_local8767_profile_v1_CPU_candidate' if value == 'V8_global8767_profile_v1_CPU_candidate' else value
    for value in old.build.__code__.co_consts)), globals())
root_source_check = FunctionType(old.root_source_check.__code__.replace(co_consts=tuple(
    'V8_local8767_profile_v1_ROOT_source_check' if value == 'V8_global8767_profile_v1_ROOT_source_check' else value
    for value in old.root_source_check.__code__.co_consts)), globals())


def build(packet_sha=None):
    manifest = _build(packet_sha)
    packet, reused, review = map(controls.load, (PACKET, REUSED_PROFILE_PACKET, REUSED_PROFILE_CHECK))
    controls.require(packet['reused_profile_packet'] == {'path': str(REUSED_PROFILE_PACKET), 'sha256': p.sha(REUSED_PROFILE_PACKET)}
        and packet['reused_profile_ROOT_source_check'] == {'path': str(REUSED_PROFILE_CHECK), 'sha256': p.sha(REUSED_PROFILE_CHECK)}
        and review['kind'] == 'V8_global8767_profile_v1_ROOT_source_check'
        and review['status'] == 'pass_CPU_source_scope_only' and review['root_source_second_look'] is True
        and review['source_sha256'] == reused['source_sha256']
        and review['reviewed_packet'] == packet['reused_profile_packet']
        and all(packet['source_sha256'].get(key) == value for key, value in reused['source_sha256'].items()),
        'Exact unchanged original profiling packet/source check required')
    return manifest

if __name__ == '__main__': main()
