"""One eight/async export, restored with ORIGINAL factory/V8 and no backward scope."""
from types import FunctionType
import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v1 as __fresh_original
import native_CURRENT_eight_async_runtime_v1 as __eight_current
import native_CURRENT_eight_async_gate_v1 as __eight_gate

globals().update({name: value for name, value in vars(__fresh_original).items() if not name.startswith('__')})
current = __eight_current
RESTORE_PACKET = __eight_gate.PACKET
SOURCE_RECORD = current.PACKET
for _name, _value in vars(__fresh_original).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__fresh_original):
        globals()[_name] = current.bound(_value, globals())


def restore_source_gate(manifest):
    require(manifest['restore_CPU_candidate']['path'] == str(RESTORE_PACKET), 'Exact additive fresh execution packet required')
    update_manifest = current.checked(manifest['CURRENT_update_manifest'])
    evidence = __eight_gate.source_gate(update_manifest)
    require(manifest['restore_CPU_candidate'] == update_manifest['eight_async_execution']['source_packet']
        and manifest['independent_restore_source_review'] == update_manifest['eight_async_execution']['independent_review']
        and all(manifest['source_sha256'].get(name) == digest for name, digest in evidence['source_sha256'].items()),
        'Original-factory fresh must bind the SAME actual eight/async source gate')
    gate.current_model(); gate.launch_review(manifest['independent_V6_source_review'])
    gate.first_cycle_gate(manifest['first_actual_cycle'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
