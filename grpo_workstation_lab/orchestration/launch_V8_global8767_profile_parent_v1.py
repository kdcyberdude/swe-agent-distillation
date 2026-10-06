"""ROOT-only separate attention profiler; default CPU dry, no live attachment."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_kv_accumulator8767_BCB_parent_v1 as previous
import V8_global8767_profile_component_v1 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/V8_global8767_profile_v1_CPU_candidate.json'
OLD_PACKET = previous.PACKET
OLD_REVIEW = LAB / 'reports/kv_accumulator8767_BCB_v1_independent_source_review.json'
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})


def build(packet_sha=None):
    candidate = controls.load(PACKET); old = controls.load(OLD_PACKET)
    controls.require(packet_sha is None or p.sha(PACKET) == packet_sha, 'Exact CPU packet SHA required')
    controls.require(candidate['CPU_tests_passed'] == 6 and candidate['CUDA_initialized'] is False
        and candidate['kind'] == 'V8_global8767_profile_v1_CPU_candidate', 'Six focused profiling CPU checks required')
    controls.require(candidate['reused_review'] == {'path': str(OLD_REVIEW), 'sha256': p.sha(OLD_REVIEW)}
        and candidate['reused_packet'] == {'path': str(OLD_PACKET), 'sha256': p.sha(OLD_PACKET)},
        'Exact unchanged B/C/B packet/review required')
    review = controls.load(OLD_REVIEW)
    controls.require(review['source_sha256'] == old['source_sha256']
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and all(candidate['source_sha256'].get(key) == value for key, value in old['source_sha256'].items()),
        'Original reused source review changed')
    controls.require(p.sha(CONFIG) == candidate['config_sha256'], 'Frozen profiling config changed')
    manifest, _ = probe.preflight(CONFIG)
    controls.require(manifest['source_sha256'] == candidate['execution_source_sha256'], 'Exact profiling source map required')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): p.sha(path) for path in (PACKET, CONFIG)})
    return manifest


def root_source_check(spec):
    packet = controls.load(PACKET); review = controls.load(spec['path'])
    controls.require(p.sha(Path(spec['path'])) == spec['sha256']
        and review['kind'] == 'V8_global8767_profile_v1_ROOT_source_check'
        and review['status'] == 'pass_CPU_source_scope_only' and review['root_source_second_look'] is True
        and review['source_sha256'] == packet['source_sha256']
        and review['reviewed_packet'] == {'path': str(PACKET), 'sha256': p.sha(PACKET)},
        'Exact ROOT profiling source second look required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--root-source-check', type=Path); parser.add_argument('--root-source-check-sha')
    args = parser.parse_args()
    controls.require(not args.execute or all((args.packet_sha, args.root_source_check, args.root_source_check_sha)),
        'ROOT launch requires exact profiling packet/source-check links')
    manifest = build(args.packet_sha)
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': manifest['id'], 'resource_request': manifest['resource_request'],
            'measured_order': list(probe.ORDER), 'untimed_original_profile_replays': 1,
            'tensor_input_shapes_captured': False, 'full_model_loaded': False, 'optimizer_steps': 0})); return
    root_source_check({'path': str(args.root_source_check.resolve()), 'sha256': args.root_source_check_sha})
    resources = live_preflight(manifest)
    OUT.mkdir(mode=0o700); p.create(OUT / 'manifest.json', manifest)
    p.create(OUT / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(OUT / 'manifest.json'), 'CPU_candidate_sha256': p.sha(PACKET),
        'optimizer_steps': 0, 'scope': probe.CONTRACT['input_scope'], **resources})
    owner = controls.launch_owned(manifest, OUT, lambda owner: None)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0}), flush=True)


if __name__ == '__main__': main()
