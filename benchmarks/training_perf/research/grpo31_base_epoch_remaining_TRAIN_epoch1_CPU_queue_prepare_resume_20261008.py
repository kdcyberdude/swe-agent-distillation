"""Prepare a held queue route to the already-admitted original epoch1 CPU audit."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo31-base-remaining-independent-TRAIN-epoch1-resume-20261008'
PLAN = HERE / (PREFIX + '-readout-audit-admitted-plan-v4.json')
PLAN_SHA = '673b25e46099633f35538b31660c02a558025ecd930c0a5ea388340aa9cf00fe'
READER = HERE / 'grpo31_base_epoch_remaining_binder_TRAIN_readout_v3_resume_20261008.py'
READER_SHA = '0c9306a98cc8c0f18b296d51c89ced9ecddbc4fd04effd23e69f79564915fa47'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if not args.prepare:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0,"payload_reads":0}')
        return
    if sha(PLAN) != PLAN_SHA or sha(READER) != READER_SHA:
        raise ValueError('Frozen root-admitted original CPU audit plan/reader changed')
    plan = json.loads(PLAN.read_text())
    result = HERE / (PREFIX + '-readout-audit-result-v1.json')
    command = ['/usr/bin/python3', str(READER), '--run', '--mode', 'audit', '--epoch', '1',
               '--plan', str(PLAN), '--output', str(result)]
    if plan['command'][:-1] != command[:-1] or result.exists():
        raise ValueError('Exact admitted original audit command and fresh result required')
    manifest = {
        'label': 'grpo31_TRAIN_rich3882_epoch1_CPU_audit_resume_20261008_v1',
        'kind': 'cpu', 'gpus': [], 'cpu_threads': 1, 'worker_threads': 1,
        'max_ram_gib': .65, 'timeout_seconds': 120, 'environment': {},
        'decision': 'Audit the genuine closed epoch1 attempt4/5 archive with the already-root-admitted '
                    'original frozen reader before any reward, CURRENT density, or K6 assembly admission.',
        'command': command, 'source_sha256': dict(plan['source_sha256'], **{str(PLAN): PLAN_SHA}),
        'default_off': True, 'dispatch_admitted': False, 'dispatch_allowed': False,
    }
    queue_path = ROOT / 'benchmarks/training_perf/gpu_queue.py'
    spec = importlib.util.spec_from_file_location('epoch1_CPU_queue_validation', queue_path)
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    queue.validate(manifest, verify_sources=False)
    preparation = {
        'schema': 'grpo31_original_epoch1_CPU_audit_queue_preparation_v1',
        'default_off': True, 'dispatch_admitted': False, 'root_enqueue_required': True,
        'original_CPU_plan': {'path': str(PLAN), 'sha256': PLAN_SHA},
        'original_reader': {'path': str(READER), 'sha256': READER_SHA},
        'helper': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'queue_manifest': manifest, 'queue_validate_shape_pass': True,
        'queue_validate_current_sources_required_at_root_enqueue': True,
        'actual_archive_or_rewards_read': False, 'GPU_HTTP_framework_calls': 0,
        'run_after': 'Root completes the exclusive all-six SFT control and retain pair and admits CPU queue allocation.',
    }
    for suffix, value in [('readout-audit-queue-preparation-v1.json', preparation),
                          ('readout-audit-queue-manifest-held-v1.json', manifest)]:
        output = HERE / (PREFIX + '-' + suffix)
        with output.open('x') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
        print(json.dumps({'path': str(output), 'sha256': sha(output)}))


if __name__ == '__main__':
    main()
