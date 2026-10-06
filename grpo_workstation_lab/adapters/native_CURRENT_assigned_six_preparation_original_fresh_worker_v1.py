"""Original factory25/V8 fresh restore; truthful assigned-six source proof only."""
from types import FunctionType
import native_CURRENT_connections_outer_MLP_fresh_restore_worker_v1 as __source

globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
__fresh_original = vars(__source)['__fresh_original']
import native_CURRENT_assigned_six_preparation_runtime_v1 as current
RESTORE_PACKET = current.ASSIGNED_PACKET
SOURCE_RECORD = current.PACKET
for _name, _value in vars(__source).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__source):
        globals()[_name] = current.bound(_value, globals())


def restore_source_gate(manifest):
    packet = current.checked(manifest['restore_CPU_candidate'])
    review = current.checked(manifest['independent_restore_source_review'])
    require(manifest['restore_CPU_candidate'] == {'path': str(RESTORE_PACKET), 'sha256': current.sha(RESTORE_PACKET)}
        and packet['kind'] == 'native_CURRENT_assigned_six_preparation_parent_v1_CPU_preparation'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['GPU_runtime_actions'] == 0
        and review['kind'] == 'native_CURRENT_assigned_six_preparation_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet'] == manifest['restore_CPU_candidate']
        and review['source_sha256'] == packet['source_sha256']
        and all(manifest['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Exact static assigned-six source packet and independent review required before earned evidence')
    update = current.checked(manifest['CURRENT_update_manifest'])
    evidence = current.assigned_source_gate(update)
    require(update['id'] == current.IDENT and update['controlled_arm'] == 'candidate'
        and manifest['restore_CPU_candidate'] == update['assigned_preparation']['source_packet']
        and manifest['independent_restore_source_review'] == update['assigned_preparation']['independent_review']
        and all(manifest['source_sha256'].get(name) == digest for name, digest in evidence['source_sha256'].items()),
        'Original fresh must bind the same actual assigned-six source and complete dynamic evidence')
    gate.current_model(); gate.launch_review(manifest['independent_V6_source_review'])
    gate.first_cycle_gate(manifest['first_actual_cycle'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
