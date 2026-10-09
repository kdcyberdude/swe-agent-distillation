"""Source-qualified held prefix2 packet; never executes the assembly."""
import ast
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-TRAIN7-independent-epoch1-resume-20261008'
WORKER = HERE / 'grpo31_TRAIN7_typed_prefix2_resume_20261008.py'
WORKER_SHA = '3d10fe416d25e856d4da98f36152485a23745efc43975d5c87b936f9361c60a9'


def link(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def main():
    began = time.monotonic()
    if list(os.sched_getaffinity(0)) != [45] or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Root allocated source-preparation CPU45 only')
    if link(WORKER)['sha256'] != WORKER_SHA:
        raise ValueError('Frozen typed-prefix2 worker changed')
    ast.parse(WORKER.read_text())
    default = subprocess.run(['/usr/bin/python3', str(WORKER)], capture_output=True, text=True, timeout=20)
    if default.returncode != 0 or default.stdout.strip() != 'DEFAULT_OFF' or default.stderr:
        raise ValueError('Frozen prefix worker must remain default off')
    proof = write(HERE / (PREFIX + '-typed-prefix2-before-prepare-source-proof-v1.json'),
        {'schema': 'grpo31_TRAIN7_typed_prefix2_before_prepare_source_proof_v1', 'status': 'PASS',
            'worker': link(WORKER), 'syntax_and_actual_default_off_CLI': True,
            'no_assembly_or_payload_JSON_load_performed': True,
            'source_proof': link(Path(__file__).resolve()),
            'GPU_HTTP_Docker_framework_calls': 0})
    prepared = subprocess.run(['/usr/bin/python3', str(WORKER), '--prepare'],
        capture_output=True, text=True, timeout=110)
    if prepared.returncode != 0:
        failure = write(HERE / (PREFIX + '-typed-prefix2-prepare-failure-v1.json'),
            {'returncode': prepared.returncode, 'stdout': prepared.stdout, 'stderr': prepared.stderr})
        raise ValueError('Retained prefix2 preparation failure: ' + str(failure))
    binding = json.loads(prepared.stdout)
    plan = json.loads(Path(binding['path']).read_text())
    if not (plan['maximum_completed_attempts'] == 2 and plan['planned_rollouts'] == 6
            and plan['default_off'] is True and plan['dispatch_admitted'] is False
            and plan['root_authorized_once'] is False):
        raise ValueError('Only held original prefix2 scope')
    actual = HERE / (PREFIX + '-typed-prefix2-admitted-plan-v1.json')
    output = HERE / (PREFIX + '-typed-prefix2-result-v1.json')
    manifest = write(HERE / (PREFIX + '-typed-prefix2-manifest-preparation-v1.json'),
        dict(label='grpo31_TRAIN7_fastapi13786_epoch1_CPU_typed_prefix2_resume_20261008_v1',
            kind='cpu', gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=1.25, timeout_seconds=120,
            command=['/usr/bin/python3', str(WORKER), '--run', '--plan', str(actual), '--output', str(output)],
            environment={}, source_sha256={**plan['source_sha256'], binding['path']: binding['sha256'],
                proof['path']: proof['sha256']}, default_off=True, dispatch_allowed=False,
            root_authorized_once=False,
            decision='Assemble original attempts0 and1 only after their genuine complete CURRENT joins. Preserve six-seed denominator, actual owners, BASE policy and rewards. Records remain null; no optimizer, K6 or quality admission.'))
    receipt = write(HERE / (PREFIX + '-typed-prefix2-packet-source-receipt-v1.json'),
        dict(schema='grpo31_TRAIN7_typed_prefix2_held_packet_receipt_v1', status='HELD_SOURCE_PREPARED',
            source_proof=proof, preparation=binding, manifest_preparation=manifest,
            original_evaluator_and_assembly_sources_unchanged=True,
            actual_current_join_inputs_hashed_streaming_only=True, actual_payload_JSON_loads=0,
            CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), math_threads=1,
                wall_seconds=time.monotonic() - began,
                parent_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                largest_sequential_child_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
                address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
                GPU_HTTP_Docker_framework_calls=0)))
    print(json.dumps({'preparation': binding, 'manifest_preparation': manifest, 'receipt': receipt}))


if __name__ == '__main__':
    main()
