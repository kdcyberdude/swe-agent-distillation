"""Root-only long-context4090 actor dispatch; default is CPU dry and no actions."""
import argparse
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import controlled_resum_4090_common_v1 as c
import controlled_resum_4090_actor_v1 as actor
import launch_context32k13_parent_v1 as parent
import launch_postupdate27_parallel_parent_v1 as parallel


def build():
    plan, pins = c.sources()
    for path in (Path(__file__), Path(c.__file__), Path(actor.__file__),
                 Path(parent.__file__), Path(parallel.__file__),
                 LAB / 'orchestration/qatservicev90_eval_parent_support_v1.py',
                 LAB / 'orchestration/lease_run_parallel_v1.py', LAB / 'inventory/hardware.json'):
        pins[str(path.relative_to(ROOT))] = c.digest(path)
    hardware = c.load(LAB / 'inventory/hardware.json')['gpus']
    req = {'artifact_root': str(c.ACTOR), 'physical_gpu_indices': [2, 3, 4],
        'gpu_uuids': [hardware[i]['uuid'] for i in (2, 3, 4)], 'ports': [8011],
        'cpu_threads': 8, 'host_ram_peak_gib_estimate': 80, 'host_ram_reserve_gib': 0,
        'docker_slots': 0, 'per_gpu_peak_vram_gib_estimate': 22.34,
        'per_gpu_peak_vram_gib_estimate_by_index': [22.34] * 3,
        'per_gpu_reserve_gib': .4, 'disk_free_min_gib': 50,
        'disk_output_quota_gib': 8, 'timeout_seconds': 14400, 'timeout_stop_seconds': 90}
    command = ['/usr/bin/env', '--chdir=' + str(ROOT),
        str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(actor.__file__)),
        '--manifest', str(c.ACTOR / 'manifest.json')]
    manifest = {'schema_version': 1, 'id': c.ACTOR.name, 'unit': c.ACTOR_UNIT,
        'command': command, 'actor_argv': plan['actor']['argv'], 'resource_request': req,
        'source_sha256': pins, 'research_max_model_len': 262144,
        'canonical_matched_policy_qualified': False, 'strict_32768_resident_proof': False,
        'optimizer_admission': False}
    actor.validate(manifest, plan)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha')
    args = parser.parse_args()
    manifest = build()
    if not args.execute:
        print(json.dumps({'status': 'CPU_default_dry_no_actions', 'id': manifest['id'],
            'source_count': len(manifest['source_sha256']), 'resource_request': manifest['resource_request'],
            'actor_argv': manifest['actor_argv'], 'launch_admitted': False}))
        return
    packet_path = LAB / 'reports/controlled_resum_4090_actor_CPU_candidate_v1.json'
    packet = parent.checked(packet_path, args.packet_sha or '')
    c.require(packet['CPU_checks_passed'] == 3 and packet['CUDA_initialized'] is False, 'Focused CPU packet required')
    parent.verify_pins(packet['source_sha256'])
    c.require(not c.TMP.exists(), 'Private short actor TMP already exists')
    resources = parallel.resource_preflight([manifest])
    c.ACTOR.mkdir(mode=0o700)
    c.p.create(c.ACTOR / 'manifest.json', manifest)
    c.p.create(c.ACTOR / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': c.digest(c.ACTOR / 'manifest.json'), **resources,
        'strict_32768_resident_proof': False, 'optimizer_admission': False})
    pre = manifest['command'][2:]
    served = manifest['actor_argv']
    allowed = [pre, served, [str(ROOT / 'benchmarks/.venv/bin/python'), *served]]
    owner = parent.launch_owned(manifest, c.ACTOR, lambda owner: None, allowed=allowed)
    print(json.dumps({'launched': c.ACTOR.name, 'original_owner': owner,
        'max_model_len': 262144, 'strict_32768_resident_proof': False}), flush=True)


if __name__ == '__main__':
    main()
