"""ROOT-only bounded8767 B/C/B launch; default CPU dry, actual result still held."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_kv_accumulator_determinism_control_parent_v1 as previous
import kv_accumulator8767_BCB_component_v1 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/kv_accumulator8767_BCB_v1_CPU_candidate.json'
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})


def build(packet_sha=None):
    candidate = controls.load(PACKET)
    controls.require(packet_sha is None or p.sha(PACKET) == packet_sha, 'Exact new CPU packet SHA required')
    controls.require(candidate['CPU_tests_passed'] == 6 and candidate['CUDA_initialized'] is False
        and candidate['kind'] == 'kv_accumulator8767_BCB_v1_CPU_candidate', 'Six focused new CPU checks required')
    controls.require(p.sha(CONFIG) == candidate['config_sha256'], 'Frozen8767 config changed')
    manifest, _ = probe.preflight(CONFIG)
    controls.require(all(manifest['source_sha256'].get(key) == value for key, value in candidate['execution_source_sha256'].items()),
        'Exact new execution source pins required')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): p.sha(path) for path in (PACKET, CONFIG)})
    return manifest


def review_gate(spec):
    packet = controls.load(PACKET); review = controls.load(spec['path'])
    controls.require(p.sha(Path(spec['path'])) == spec['sha256']
        and review['kind'] == 'kv_accumulator8767_BCB_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['source_sha256'] == packet['source_sha256']
        and review['reviewed_packet'] == {'path': str(PACKET), 'sha256': p.sha(PACKET)},
        'Exact independent new boundary review required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--review', type=Path); parser.add_argument('--review-sha')
    args = parser.parse_args()
    controls.require(not args.execute or all((args.packet_sha, args.review, args.review_sha)),
        'ROOT launch requires exact new packet and review links')
    manifest = build(args.packet_sha)
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': manifest['id'], 'resource_request': manifest['resource_request'],
            'measured_order': list(probe.ORDER), 'full_model_loaded': False, 'optimizer_steps': 0})); return
    review_gate({'path': str(args.review.resolve()), 'sha256': args.review_sha})
    resources = live_preflight(manifest)
    OUT.mkdir(mode=0o700); p.create(OUT / 'manifest.json', manifest)
    p.create(OUT / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(OUT / 'manifest.json'), 'CPU_candidate_sha256': p.sha(PACKET),
        'optimizer_steps': 0, 'scope': probe.CONTRACT['input_scope'], **resources})
    owner = controls.launch_owned(manifest, OUT, lambda owner: None)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0}), flush=True)


if __name__ == '__main__': main()
