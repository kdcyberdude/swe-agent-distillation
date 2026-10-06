"""Explicit three-owner CPU review and actual capacity admission boundaries."""
from pathlib import Path
from types import FunctionType

import single5090_native_K6_launch_chain_gate_v1 as prior
for name, value in prior.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
import PP1_three_actor_binding_v1 as multi

PACKET = LAB / 'reports/PP1_three_actor_K6_v1_CPU_candidate.json'


def launch_review(spec):
    row = prior.review_gate(spec, 'PP1_three_actor_K6_v1_independent_source_review', PACKET)
    proof.require(row['reviewed_packet'] == {'path': str(PACKET), 'sha256': proof.sha(PACKET)}, 'Exact reviewed successor packet required')
    return row


def source_pins():
    return proof.load(PACKET)['source_sha256']


def actual_capacity_bundle(bundle):
    multi.validate_bundle(bundle)
    import single5090_native_policy_actor_parent_v1 as actor
    import resume_frozen_compactor_actor_parent_v3 as frozen48
    pins, indices = {}, []
    for binding in bundle['actors']:
        service = binding['acting']; root = Path(service['artifact_root'])
        manifest = proof.load(root / 'manifest.json'); req = manifest['resource_request']
        proof.require(manifest['actor_manifest_kind'] == 'single5090_native_current_head_actor_v1'
            and req['physical_gpu_indices'] in ([0], [1], [5]) and req['host_ram_peak_gib_estimate'] == 48
            and req['host_ram_reserve_gib'] == 0 and req['cpu_threads'] == 8
            and manifest['host_RAM48_actual_highwater_required'] is True,
            'Every selected PP1 UUID needs its actual capacity and explicit 48GiB admission')
        gpu = req['physical_gpu_indices'][0]; indices.append(gpu)
        capacity = FunctionType(actor.capacity_prerequisite.__code__, {**actor.__dict__, 'GPU': gpu})(manifest['actual_single5090_capacity'])
        actor.host_ram_gate(48, manifest['actual_host_highwater'], manifest['actual_single5090_capacity'], capacity)
        proof.require(manifest['unit'] == service['unit'] and req['gpu_uuids'] == [proof.load(LAB / 'inventory/hardware.json')['gpus'][gpu]['uuid']], 'Actual owner GPU mapping differs')
        for spec in (manifest['actual_single5090_capacity'], manifest['actual_host_highwater']): pins.update(prior.pinned(spec))
        pins[str((root / 'manifest.json').relative_to(ROOT))] = proof.sha(root / 'manifest.json')
    proof.require(sorted(indices) == [0, 1, 5], 'Three distinct required 5090 UUIDs required')
    root = Path(bundle['actors'][0]['summary']['artifact_root'])
    frozen = proof.load(root / 'manifest.json'); req = frozen['resource_request']
    proof.require(frozen['actor_manifest_kind'] == 'resum_frozen_compactor_actor_v1'
        and req['physical_gpu_indices'] == [2, 3, 4] and req['host_ram_peak_gib_estimate'] == 48
        and req['host_ram_reserve_gib'] == 0 and req['cpu_threads'] == 8 and frozen.get('frozen_policy') is True
        and frozen.get('current_head_capture_enabled') is False and 'current_head_capture' not in frozen,
        'Explicit adapter-free frozen48 PP3 successor required')
    required = LAB / 'orchestration/resume_frozen_compactor_actor_parent_v3.py'
    proof.require(frozen['source_sha256'].get(str(required.relative_to(ROOT))) == proof.sha(required), 'Original reviewed frozen48 source required')
    frozen48.host_highwater_gate(frozen['actual_PP3_host_highwater'], frozen['actor_argv'])
    pins.update(prior.pinned(frozen['actual_PP3_host_highwater']))
    pins[str((root / 'manifest.json').relative_to(ROOT))] = proof.sha(root / 'manifest.json')
    return {'source_sha256': pins, 'capacity_scope': 'three_actual_PP1_UUIDs_only',
        'frozen_peak_scope': 'original_actual_PP3_only', 'aggregate_host_RAM_GiB': 220,
        'aggregate_CPU_threads': 40, 'PP1_actual_peak_limit_GiB': 40, 'PP1_margin_GiB': 8}
