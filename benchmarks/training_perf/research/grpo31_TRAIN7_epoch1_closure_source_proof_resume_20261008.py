"""Bounded default-off source proof; never audits payloads or starts jobs."""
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
WORKERS = ['grpo31_TRAIN7_epoch1_closure_prepare_resume_20261008.py',
    'grpo31_TRAIN7_typed_prefix2_resume_20261008.py',
    'grpo31_SHARED_BASE_root_review_prepare_resume_20261008.py']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    began = time.monotonic()
    if list(os.sched_getaffinity(0)) != [45] or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Exact bounded CPU45-only source preparation required')
    calls = []
    for name in WORKERS:
        path = HERE / name
        ast.parse(path.read_text())
        command = ['/usr/bin/python3', str(path)]
        child = subprocess.run(command, capture_output=True, text=True, timeout=20)
        if child.returncode != 0 or child.stdout.strip() != 'DEFAULT_OFF' or child.stderr:
            raise ValueError('Actual CLI must remain default off: ' + name)
        calls.append(dict(command=command, exit_code=child.returncode,
            stdout=child.stdout, stderr=child.stderr, source_sha256=sha(path)))
    typed = ast.parse((HERE / WORKERS[1]).read_text())
    stable_calls = [ast.unparse(node) for node in ast.walk(typed)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'stable.assemble']
    if stable_calls != ['stable.assemble(exports, plan)']:
        raise ValueError('Exactly one unchanged original stable assembly call')
    closure_path = HERE / (PREFIX + '-postrun-closure-preparation-v1.json')
    closure = json.loads(closure_path.read_text())
    if not (closure['dispatch_admitted'] is False and closure['GPU_receipt_fields']['exit_code'] == 0
            and closure['full_payload_hash_reads'] == closure['full_payload_JSON_loads'] == 0
            and len(closure['chunk_routes']) == 8
            and [row['call_start'] for row in closure['chunk_routes']] == list(range(0, 60, 8))
            and sum(row['call_count'] for row in closure['chunk_routes']) == 60):
        raise ValueError('Only the exact held post-run closure inventory')
    result = dict(schema='grpo31_TRAIN7_epoch1_closure_source_proof_v1', status='PASS',
        default_off_CLI_checks=calls, unchanged_stable_assemble_call=True,
        actual_payload_audit_or_density_export_performed=False,
        closure_preparation=dict(path=str(closure_path), sha256=sha(closure_path)),
        first_draft_failure_retained=dict(exit_code=1,
            error='ValueError: Exact closed original epoch1 queue route required',
            cause='The draft compared the literal {output} in the held manifest with the queue-expanded worker path.',
            correction='Compare only the exact queue expansion of {output}; no original plan, manifest, reader, payload or outcome changed.'),
        source_proof=dict(path=str(Path(__file__).resolve()), sha256=sha(Path(__file__).resolve())),
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), math_threads=1,
            wall_seconds=time.monotonic() - began,
            parent_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            largest_sequential_child_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
            address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            GPU_HTTP_Docker_framework_calls=0),
        optimizer_admission=False, K6_admission=False, quality_admission=False)
    output = HERE / (PREFIX + '-closure-source-proof-v1.json')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(path=str(output), sha256=sha(output), CPU_resources=result['CPU_resources'])))


if __name__ == '__main__':
    main()
