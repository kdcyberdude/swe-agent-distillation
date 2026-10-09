"""Prepare a held strict TRAIN27 source-overlay CPU reader; never dispatch."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from e2b_next_TRAIN27_source_overlay_CPU_proof_resume_20261009_v1 import sha, ref

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import gpu_queue


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    old_path = HERE/'e2b-next-TRAIN27-readout-actual-input-draft-resume-20261009-v2.json'
    proof_path = HERE/'e2b-next-TRAIN27-source-overlay-CPU-proof-resume-20261009-v1.json'
    proof = read(proof_path)
    assert proof['status'] == 'REAL_ARCHIVED_ADMISSION_PASS_STRICT_PACKET_AND_SOURCE_REJECTIONS'
    for path, digest in proof['source_sha256'].items():
        assert sha(path) == digest, path
    reader = HERE/'e2b_next_TRAIN27_readout_resume_20261009_v2.py'
    failed_plan = HERE/'e2b-next-TRAIN27-readout-admitted-plan-resume-20261009-v1.json'
    failed_review = HERE/'e2b-next-TRAIN27-readout-admitted-plan-resume-20261009-v1-root-review.json'
    draft = copy.deepcopy(read(old_path))
    draft.update(reader=str(reader), reader_sha256=sha(reader), CPU_source_proof=ref(proof_path),
        proposed_CPU_output=str(HERE/'e2b-next-TRAIN27-readout-resume-20261009-result-v3.json'),
        hold_reason='HELD for root source/cost/scheduling admission. Exact original source-overlay admission passed; prior strict reader C1 retained. No semantic readout or GPU rerun dispatched.')
    draft['source_sha256'] = {**draft['source_sha256'], **proof['source_sha256'],
        **{str(path): sha(path) for path in (Path(__file__).resolve(), proof_path, old_path, failed_plan, failed_review)}}
    draft_path = HERE/'e2b-next-TRAIN27-readout-source-overlay-preparation-resume-20261009-v3.json'
    write(draft_path, draft)
    actual_plan = HERE/'e2b-next-TRAIN27-readout-admitted-plan-resume-20261009-v2.json'
    manifest = {'label': 'e2b_next_TRAIN27_CPU_readout_resume_20261009_v3', 'kind': 'cpu', 'gpus': [],
        'cpu_threads': 1, 'worker_threads': 1, 'max_ram_gib': 2, 'timeout_seconds': 150,
        'environment': {}, 'default_off': True, 'dispatch_allowed': False, 'diagnostic_timing': True,
        'decision': draft['decision'], 'hold_reason': draft['hold_reason'],
        'command': ['/usr/bin/python3', str(reader), '--run', '--plan', str(actual_plan),
            '--output', draft['proposed_CPU_output']],
        'source_sha256': {**draft['source_sha256'], str(draft_path): sha(draft_path)}}
    gpu_queue.validate(manifest, verify_sources=False)
    manifest_path = HERE/'e2b-next-TRAIN27-readout-manifest-source-overlay-preparation-resume-20261009-v3.json'
    write(manifest_path, manifest)
    guide = {'schema': 'TRAIN27_exact_source_overlay_CPU_root_admission_guide_v1',
        'status': 'DEFAULT_OFF_READY_ROOT_ADMISSION_ONLY', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'CPU_plan_input': ref(draft_path), 'CPU_manifest_input': ref(manifest_path), 'CPU_source_proof': ref(proof_path),
        'reader': ref(reader),
        'actual_CPU_plan_path': str(actual_plan),
        'suggested_actual_CPU_manifest_path': str(HERE/'e2b-next-TRAIN27-readout-manifest-resume-20261009-v2.json'),
        'CPU_output_path': draft['proposed_CPU_output'], 'job_label': manifest['label'],
        'sole_narrow_change': 'Accept packet source_sha256 equal to the exact actual root AP source closure; every other protected packet field equals the held preparation. The complete original source/archive/resource/operation admission body remains unchanged by an exact inverse seam.',
        'root_steps': [
            'Preserve all failed CPUv2 plans, job, launch, C1 receipt and log. Copy the new held CPU draft to the fixed NEW actual_CPU_plan_path; root sets dispatch_admitted=true, default_off=false, hold_reason=null and adds its actual CPU root-review reference/source pin plus held draft/proof pins. Keep operation and all original semantic/resource fields unchanged.',
            'Copy the held CPU manifest to a fresh actual CPU manifest. Set dispatch_allowed=true, default_off=false, hold_reason=null; preserve command and CPU/no-GPU limits. Source closure includes actual CPU plan SHA, complete actual CPU plan sources, held MF and exact root-review pins.',
            'Root validates actual manifest and live-source hashes, then checks queue scheduling before enqueue. Full six-GPU controlled comparisons retain priority and isolation; this proof never dispatches.',
            'Interpret the actual strict result after closure. Raw GPU C0 and reported0x6 remain provisional until strict source/q/graph/grader/reset/image/summary/cleanup checks pass. If qualified, original zero-variance skip remains required; no genuine learner update or complete-cycle quality/performance claim.'],
        'resource_limits': {'kind': 'cpu', 'GPUs': [], 'CPU_threads': 1, 'math_threads': 1,
            'RAM_GiB': 2, 'reader_seconds': 110, 'queue_seconds': 150},
        'original_semantic_assess_and_execution_marshaled_code_identical': True,
        'actual_closed_archive_admission_positive_and_three_negatives_pass': True,
        'GPU_HTTP_framework_calls': 0, 'queue_mutations': 0, 'training_reruns': 0}
    guide_path = HERE/'e2b-next-TRAIN27-source-overlay-readout-root-admission-guide-resume-20261009-v1.json'
    write(guide_path, guide)
    print(json.dumps({'draft': ref(draft_path), 'manifest': ref(manifest_path), 'guide': ref(guide_path),
        'reader': ref(reader), 'helper': ref(HERE/'e2b_next_TRAIN27_source_overlay_admission_resume_20261009_v1.py'),
        'proof': ref(proof_path), 'source_count': len(manifest['source_sha256'])}))


if __name__ == '__main__':
    main()
