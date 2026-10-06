"""Root-only bounded cache discriminator; default dry run performs no launches."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'orchestration'))
sys.path.insert(0, str(LAB / 'adapters'))
import launch_actor93_marlin_geometry_component_parent_v4 as previous
import marlin_cache_discriminator_v1 as probe

controls, p = previous.controls, previous.p
PACKET = LAB / 'reports/marlin_cache_discriminator_v1_CPU_candidate.json'
CONFIG = LAB / 'configs/marlin_cache_discriminator_v1.json'
OUT = probe.OUT
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.__dict__, 'O': OUT})


def build(packet_sha=None):
    candidate = controls.load(PACKET)
    controls.require(packet_sha is None or p.sha(PACKET) == packet_sha, 'Concrete CPU packet changed')
    controls.require(candidate['CPU_tests_passed'] == 4 and candidate['CUDA_initialized'] is False,
        'Focused CPU checks required')
    controls.require(p.sha(CONFIG) == candidate['config_sha256'], 'Concrete config changed')
    manifest = controls.load(CONFIG)
    probe.preflight(CONFIG)
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): p.sha(path) for path in (PACKET, CONFIG)})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha')
    args = parser.parse_args()
    controls.require(not args.execute or args.packet_sha is not None, 'Root execution requires the concrete CPU packet SHA')
    manifest = build(args.packet_sha)
    if not args.execute:
        print(json.dumps({'CPU_dry_run_only': True, 'id': manifest['id'],
            'source_count': len(manifest['source_sha256']), 'resource_request': manifest['resource_request'],
            'optimizer_steps': 0, 'full_model_loaded': False}))
        return
    resources = live_preflight(manifest)
    OUT.mkdir(mode=0o700)
    p.create(OUT / 'manifest.json', manifest)
    p.create(OUT / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(OUT / 'manifest.json'), 'CPU_candidate_sha256': p.sha(PACKET),
        'optimizer_steps': 0, 'scope': probe.CONTRACT['input_scope'], **resources})
    owner = controls.launch_owned(manifest, OUT, lambda owner: None)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0}), flush=True)


if __name__ == '__main__':
    main()
