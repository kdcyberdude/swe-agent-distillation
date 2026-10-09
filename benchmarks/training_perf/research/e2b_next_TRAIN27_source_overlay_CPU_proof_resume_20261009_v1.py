"""Bounded no-dispatch proof of the actual closed TRAIN27 source-overlay admission."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import marshal
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import types

import e2b_next_TRAIN27_readout_resume_20261009_v1 as original_reader
import e2b_next_TRAIN27_readout_resume_20261009_v2 as reader
import e2b_next_TRAIN27_source_overlay_admission_resume_20261009_v1 as admission

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GPU_JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN27_K6_collectors_resume_20261009_gpu0_v3'
CPU_JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN27_CPU_readout_resume_20261009_v2'
PROOF = HERE/'e2b-next-TRAIN27-source-overlay-CPU-proof-resume-20261009-v1.json'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8*2**20):
            result.update(chunk)
    return result.hexdigest()


def ref(path):
    return {'path': str(path), 'sha256': sha(path)}


def main():
    began = time.monotonic()
    assert os.sched_getaffinity(0) == {45} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    draft_path = HERE/'e2b-next-TRAIN27-readout-actual-input-draft-resume-20261009-v2.json'
    draft = read(draft_path)
    actual = read(draft['operation']['admitted_plan']['path'])
    prep = read(draft['operation']['preparation']['path'])
    changes = [key for key in set(prep['packet']) | set(actual['packet'])
        if prep['packet'].get(key) != actual['packet'].get(key)]
    assert changes == ['source_sha256'] and admission.packet_source_overlay(actual, prep)
    assert read(ROOT/'benchmarks/task_ids.json')[26] == 'fastapi_14306'
    assert prep['selected_task'] == actual['selected_task'] == {'task_number': 27, 'instance_id': 'fastapi_14306'}
    old = original_reader.prepared()
    new = reader.prepared()
    assert marshal.dumps(old.assess.__code__) == marshal.dumps(new.assess.__code__)
    assert marshal.dumps(old.main.__code__) == marshal.dumps(new.main.__code__)
    for key in old.assess.__globals__:
        if key not in ('__file__', 'admitted', 'assess', 'main'):
            before, after = old.assess.__globals__[key], new.assess.__globals__[key]
            if isinstance(before, types.FunctionType):
                assert marshal.dumps(before.__code__) == marshal.dumps(after.__code__), key
            else:
                assert before == after, key
    changed, source = admission.admission_source()
    assert changed.replace(admission.AFTER, admission.BEFORE) == source
    failed = read(CPU_JOB/'receipt.json')
    assert failed['exit_code'] == 1 and failed['reason'] == 'completed' and not failed['timed_out']
    assert 'Protected collector-only contract changed: packet' in (CPU_JOB/'log.txt').read_text()
    assert not Path(draft['proposed_CPU_output']).exists()
    # The complete original admission body runs on the actual immutable job and archives.
    actual_admission = admission.prepared()
    job, executed, launch, receipt = actual_admission(draft)
    assert job == GPU_JOB and executed == actual and receipt['exit_code'] == 0
    original_pinned = actual_admission.__globals__['pinned']
    negative = []
    cases = [
        ('protected_episode_timeout', lambda value: value['packet'].__setitem__('episode_timeout_seconds', 119),
            'Protected collector-only contract changed: packet'),
        ('packet_source_join', lambda value: value['packet']['source_sha256'].__setitem__(next(iter(value['source_sha256'])), '0'*64),
            'Protected collector-only contract changed: packet'),
        ('outer_root_source_closure', lambda value: (value['source_sha256'].__setitem__(next(iter(value['source_sha256'])), '0'*64),
            value['packet'].__setitem__('source_sha256', copy.deepcopy(value['source_sha256']))),
            'Exact archived executable/proof closure differs'),
    ]
    for name, mutate, expected in cases:
        altered = copy.deepcopy(actual)
        mutate(altered)
        def pinned(authority):
            value = original_pinned(authority)
            return altered if authority['path'] == draft['operation']['admitted_plan']['path'] else value
        scope = {**actual_admission.__globals__, 'pinned': pinned}
        test = types.FunctionType(actual_admission.__code__, scope)
        try:
            test(draft)
        except (AssertionError, RuntimeError, ValueError) as error:
            assert expected in str(error), (name, str(error))
            negative.append({'case': name, 'status': 'REJECTED', 'first_error': str(error),
                'method': 'one in-memory operation input mutation; every other actual file and archive unchanged'})
        else:
            raise AssertionError('Negative admission accepted: '+name)
    off = subprocess.run(['/usr/bin/python3', str(Path(reader.__file__))],
        check=True, capture_output=True, text=True, timeout=10)
    assert json.loads(off.stdout) == {'dispatch_allowed': False, 'GPU_HTTP_framework_calls': 0}
    sources = [Path(__file__).resolve(), Path(admission.__file__), Path(reader.__file__), Path(original_reader.__file__),
        Path(admission.original.__file__), draft_path, CPU_JOB/'receipt.json', CPU_JOB/'job.json', CPU_JOB/'launch.json',
        CPU_JOB/'log.txt', GPU_JOB/'receipt.json', GPU_JOB/'job.json', GPU_JOB/'launch.json',
        Path(draft['operation']['admitted_plan']['path']), Path(draft['operation']['preparation']['path'])]
    result = {'schema': 'TRAIN27_exact_actual_root_packet_source_overlay_CPU_proof_v1',
        'status': 'REAL_ARCHIVED_ADMISSION_PASS_STRICT_PACKET_AND_SOURCE_REJECTIONS',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': {str(path): sha(path) for path in sources},
        'actual_GPU_operation': draft['operation'], 'retained_failed_CPU_receipt': ref(CPU_JOB/'receipt.json'),
        'retained_failed_CPU_output_absent': True, 'packet_changed_keys': changes,
        'all_other_41_packet_fields_exact': True, 'root_packet_source_sha_equals_exact_AP_sources': True,
        'original_complete_admission_source_inverse_pass': True,
        'original_semantic_assess_and_main_marshaled_code_identical': True,
        'original_geometry_q_masks_graph_reset_image_grader_summary_cleanup_gates_retained': True,
        'real_closed_job_and_full_archived_source_admission_pass': True,
        'negative_admission_checks': negative, 'default_off_stdout': json.loads(off.stdout),
        'strict_semantic_assess_run': False, 'reward_qualification': 'UNKNOWN_PENDING_ROOT_ADMITTED_READER',
        'optimizer_or_learner_admitted': False, 'wholecycle_or_quality_qualified': False,
        'resources': {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'math_threads': 1,
            'wall_seconds': time.monotonic()-began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'AS_limit_bytes': 2**30, 'GPU_HTTP_framework_calls': 0, 'queue_mutations': 0, 'training_reruns': 0}}
    assert result['resources']['wall_seconds'] <= 180 and result['resources']['peak_RSS_bytes'] < 2**30
    with PROOF.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'proof': ref(PROOF), 'resources': result['resources']}))


if __name__ == '__main__':
    main()
