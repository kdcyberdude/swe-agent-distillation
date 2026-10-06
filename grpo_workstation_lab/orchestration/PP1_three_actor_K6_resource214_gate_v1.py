"""Original three-owner proofs; explicit 6GiB Docker/214GiB pool admission."""
from pathlib import Path
import PP1_three_actor_K6_gate_v1 as _resource_gate_source_v1

for name, value in _resource_gate_source_v1.__dict__.items():
    if not name.startswith('__'): globals()[name] = value

PACKET = LAB / 'reports/PP1_three_actor_K6_resource214_v1_CPU_candidate.json'
DOCKER_GiB = 6
CONTROLLER_GiB = 4
COLLECTOR_GiB = CONTROLLER_GiB + 3 * DOCKER_GiB
POOL_GiB = 3 * 48 + 48 + COLLECTOR_GiB


def resource_review(spec):
    row = prior.review_gate(spec, 'PP1_three_actor_K6_resource214_v1_independent_source_review', PACKET)
    proof.require(row['reviewed_packet'] == {'path': str(PACKET), 'sha256': proof.sha(PACKET)},
        'Exact reviewed resource214 packet required')
    return row


def actual_capacity_bundle(bundle):
    admission = _resource_gate_source_v1.actual_capacity_bundle(bundle)
    actors = [proof.load(Path(binding['acting']['artifact_root']) / 'manifest.json')
        for binding in bundle['actors']]
    frozen = proof.load(Path(bundle['actors'][0]['summary']['artifact_root']) / 'manifest.json')
    total = sum(row['resource_request']['host_ram_peak_gib_estimate'] for row in actors)
    total += frozen['resource_request']['host_ram_peak_gib_estimate'] + COLLECTOR_GiB
    proof.require(total == POOL_GiB == 214, 'Actual48GiB owners plus4+3x6GiB collector required')
    return {**admission, 'aggregate_host_RAM_GiB': total, 'collector_host_RAM_GiB': COLLECTOR_GiB,
        'controller_host_RAM_GiB': CONTROLLER_GiB, 'Docker_memory_limit_bytes': DOCKER_GiB * 2**30}
