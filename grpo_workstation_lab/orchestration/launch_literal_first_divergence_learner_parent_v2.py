"""Root-only one-forward literal learner dispatch after the trace actor closes."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_actor93_marlin_geometry_component_parent_v4 as previous
import literal_first_divergence_learner_v2 as learner

controls, p = previous.controls, previous.p
PACKET = LAB / 'reports/literal_first_divergence_learner_v2_CPU_candidate.json'
CONFIG = LAB / 'configs/literal_first_divergence_learner_v2.json'
OUT = learner.OUT
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.__dict__, 'O': OUT})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha')
    args = parser.parse_args()
    candidate = controls.load(PACKET)
    controls.require(candidate['CPU_tests_passed'] == 7 and candidate['CUDA_initialized'] is False,
        'Seven focused CPU checks required')
    controls.require(p.sha(CONFIG) == candidate['config_sha256'], 'Frozen one-forward config changed')
    controls.require(not args.execute or args.packet_sha == p.sha(PACKET), 'Root execution requires the concrete packet SHA')
    manifest, _, _ = learner.preflight(CONFIG, cpu_only=True)
    controls.verify_pins(manifest['source_sha256'])
    learner.identity.model_identity(ROOT / manifest['model_identity_receipt'])
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): p.sha(path) for path in (PACKET, CONFIG)})
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': manifest['id'], 'source_count': len(manifest['source_sha256']),
            'resource_request': manifest['resource_request'], 'backbone_forwards': 1, 'optimizer_steps': 0}))
        return
    resources = live_preflight(manifest)
    OUT.mkdir(mode=0o700)
    p.create(OUT / 'manifest.json', manifest)
    p.create(OUT / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(OUT / 'manifest.json'), 'CPU_candidate_sha256': p.sha(PACKET),
        'optimizer_steps': 0, 'scope': manifest['scope'], **resources})
    owner = controls.launch_owned(manifest, OUT, lambda owner: None)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0}), flush=True)


if __name__ == '__main__':
    main()
