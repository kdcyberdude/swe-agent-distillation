"""Root-only bounded attention qualification; default dry path is CPU-only."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_marlin_cache_discriminator_parent_v1 as previous
import kv_accumulator_determinism_control_v1 as probe

controls, p = previous.controls, previous.p
PACKET = LAB / 'reports/kv_accumulator_determinism_control_v1_CPU_candidate.json'
CONFIG = probe.CONFIG
OUT = probe.OUT
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha')
    args = parser.parse_args()
    candidate = controls.load(PACKET)
    controls.require(candidate['CPU_tests_passed'] == 2 and candidate['CUDA_initialized'] is False, 'Two focused CPU checks required')
    controls.require(p.sha(CONFIG) == candidate['config_sha256'], 'Frozen attention config changed')
    controls.require(not args.execute or args.packet_sha == p.sha(PACKET), 'Root requires exact CPU packet SHA')
    manifest, _ = probe.preflight(CONFIG)
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): p.sha(path) for path in (PACKET, CONFIG)})
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': manifest['id'], 'resource_request': manifest['resource_request'],
            'timed_pairs_per_rank': 1, 'full_model_loaded': False, 'optimizer_steps': 0}))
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
