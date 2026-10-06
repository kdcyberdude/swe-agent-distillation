"""Root-only conditional postsummary5090 replay; default dry performs no actions."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_postupdate27_parallel_parent_v1 as parallel

ID = 'LONG32KSUMMARYATTENTIONPAIRWORLD35090V2'
UNIT = 'grpo-lab-long32ksummaryattentionpairworld35090v2.service'
O = G / 'experiments' / ID
TEMPLATE = G / 'reports/long32k_summary_attention_two_arm_world3_5090_replay_v2_root_template.json'
PACKET = G / 'reports/long32k_summary_attention_two_arm_world3_5090_replay_v2_CPU_candidate.json'
EVIDENCE = G / 'experiments/LONG32KSUMMARYPOSTCOMPACTIONCPU2/evidence_v2.json'
REVIEW = G / 'reports/gemma_tiled_efficient_training_v9_independent_CPU_source_review_replay_compat_v1.json'
p, require = parallel.p, parallel.require


def build(packet_sha, evidence_sha=None, review_sha=None, amendment=None, amendment_sha=None):
    packet = parallel.parent.checked(PACKET, packet_sha)
    require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and packet['optimizer_admission'] is False, 'Frozen conditional CPU source packet required')
    template = parallel.parent.checked(TEMPLATE, packet['root_template_sha256'])
    m = copy.deepcopy(template['manifest'])
    require(m['id'] == ID and m['unit'] == UNIT and m['resource_request']['physical_gpu_indices'] == [0, 1, 5],
        'Exact fresh5090 namespace required')
    pins = dict(packet['source_sha256'])
    pins[str(PACKET.relative_to(R))] = packet_sha
    pins[str(TEMPLATE.relative_to(R))] = packet['root_template_sha256']
    m['source_sha256'] = pins
    m['actual_postcompaction_evidence'] = {'path': str(EVIDENCE), 'sha256': evidence_sha}
    m['independent_source_review'] = {'path': str(REVIEW), 'sha256': review_sha}
    m['root_resource_amendment'] = {'path': None if amendment is None else str(Path(amendment).resolve()),
        'sha256': amendment_sha}
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha', required=True)
    parser.add_argument('--evidence-sha')
    parser.add_argument('--review-sha')
    parser.add_argument('--resource-amendment', type=Path)
    parser.add_argument('--resource-amendment-sha')
    args = parser.parse_args()
    m = build(args.packet_sha, args.evidence_sha, args.review_sha,
        args.resource_amendment, args.resource_amendment_sha)
    if not args.execute:
        print(json.dumps({'status': 'CPU_default_dry_no_actions', 'id': ID,
            'source_count': len(m['source_sha256']), 'actual_postcompaction_evidence': m['actual_postcompaction_evidence'],
            'resource_request': m['resource_request'], 'runtime_admission': False, 'optimizer_admission': False}))
        return
    require(all((args.evidence_sha, args.review_sha, args.resource_amendment, args.resource_amendment_sha)),
        'Actual completed postsummary evidence, attention review and measured root resource amendment required')
    for spec in (m['actual_postcompaction_evidence'], m['independent_source_review'], m['root_resource_amendment']):
        path = Path(spec['path']).resolve()
        require(path.is_relative_to(R), 'Evidence path escaped repository')
        value = parallel.parent.checked(path, spec['sha256'])
        m['source_sha256'][str(path.relative_to(R))] = spec['sha256']
        if spec is m['root_resource_amendment']:
            require(value['kind'] == 'controlled_resum_4090_actual_warm_actor_memory_bound_amendment_v1'
                and value['same_actual_owner_verified'] is True
                and value['GPU_model_math_or_protocol_changed'] is False
                and value['unchanged_zero_swap'] is True
                and value['original_memory_max_bytes'] == 80 * 1024**3
                and value['after_actual_memory_max_bytes'] == 64 * 1024**3,
                'Exact measured resource-only controlled actor amendment required')
            actor_out = G / 'experiments/CONTROLLEDRESUM4090ACTOR1'
            require(parallel.load(actor_out / 'parent_owned_v1.json') == value['original_owner']
                and p.sha(actor_out / 'manifest.json') == value['unchanged_manifest_sha256']
                and p.sha(actor_out / 'server_config.json') == value['unchanged_server_config_sha256'],
                'Original warm actor or frozen protocol changed')
            for name in ('parent_owned_v1.json', 'manifest.json', 'server_config.json'):
                source = actor_out / name
                m['source_sha256'][str(source.relative_to(R))] = p.sha(source)
        if spec is m['actual_postcompaction_evidence']:
            for relative, expected in value['source_sha256'].items():
                require(relative not in m['source_sha256'] or m['source_sha256'][relative] == expected,
                    'Episode evidence/source closure conflicts')
                m['source_sha256'][relative] = expected
    parallel.parent.verify_pins(m['source_sha256'])
    # The reused parallel gate counts new estimates; include the entire reserve in its budget copy.
    accounted = copy.deepcopy(m)
    accounted['resource_request']['host_ram_peak_gib_estimate'] += accounted['resource_request']['host_ram_reserve_gib']
    accounted['resource_request']['host_ram_reserve_gib'] = 0
    resources = parallel.resource_preflight([accounted])
    parallel.create_private(O)
    p.create(O / 'manifest.json', m)
    subprocess.run([str(R / 'benchmarks/.venv/bin/python'),
        str(G / 'adapters/long32k_summary_attention_two_arm_world3_5090_replay_v2.py'),
        '--manifest', str(O / 'manifest.json'), '--preflight-only'], check=True, timeout=180,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
             'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}, capture_output=True, text=True)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'validation_only': True,
        'optimizer_admission': False, 'canonical_matched_policy_qualified': False,
        'root_resource_amendment': m['root_resource_amendment'], **resources})
    owner = parallel.parent.launch_owned(m, O, lambda owner: None)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'resources': resources,
        'validation_only': True, 'optimizer_admission': False}), flush=True)


if __name__ == '__main__': main()
