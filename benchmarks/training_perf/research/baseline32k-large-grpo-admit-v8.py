"""Admit the original TRAIN8 pending seed5 continuation with retained source evidence.

CPU only. Collection is not a learner update or a complete-cycle baseline.
"""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return dict(path=str(path), sha256=sha(path))


def write(path, document):
    with path.open('x') as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return link(path)


def review(sources, path, scope, **evidence):
    began = time.monotonic()
    size = sum(Path(name).stat().st_size for name in sources)
    assert size < 2 * 2**30
    for name, digest in sources.items():
        assert Path(name).is_relative_to(ROOT)
        assert sha(name) == digest, 'Prepared source changed: ' + name
        assert time.monotonic() - began < 120
    return write(path, dict(source_review_passed=True, blockers=[],
        checked_at_UTC=datetime.now(timezone.utc).isoformat(),
        reviewed_source_sha256=sources, actual_source_bytes_read=size,
        source_scan_seconds=time.monotonic()-began, CPU_affinity=[45],
        decision=scope, GPU_Docker_framework_calls=0, optimizer_admission=False,
        complete_cycle_qualified=False, numerical_qualified=False,
        pilot_quality_qualified=False, broader_quality_qualified=False, **evidence))


def main():
    assert os.sched_getaffinity(0) == {45}
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, UUIDS, sample
    owners = sample(LAB)
    assert not owners['active_lab_jobs']
    assert all(all(row['type'] == 'G' for row in owners['gpus'][i]['owners']) for i in range(6))
    preflight_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-counter-only-preflight-v1'
    preflight_path = preflight_job/'worker/result.json'
    preflight = json.loads(preflight_path.read_text())
    closure = json.loads((preflight_job/'worker/large-counter-closure.json').read_text())
    receipt = json.loads((preflight_job/'receipt.json').read_text())
    assert preflight['preflight_passed'] and preflight['all_six_actual_counters_ready']
    assert preflight['optimizer_steps'] == preflight['complete_cycles'] == 0
    assert receipt['exit_code'] == 0 and len(closure['records']) == 6
    assert sorted(row['gpu'] for row in closure['records']) == list(range(6))
    assert all(row['exit_code'] == 0 for row in closure['records'])
    content_path = HERE/'baseline32k-large-grpo-cycle-model-full-content-v1.json'
    content = json.loads(content_path.read_text())
    stat = Path(content['model_path']).stat()
    actual = dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size,
                  mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)
    assert content['status'] == 'pass' and content['stable_identity']
    assert content['original_full_hash_matches'] and actual == content['after_stat']
    assert content['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    prefix = 'baseline32k-large-grpo-cycle-task8-epoch2-resume-20261008-'
    prep_path = HERE/(prefix+'preparation-v8.json')
    prep = json.loads(prep_path.read_text())
    assert prep['default_off'] and not prep['dispatch_admitted']
    assert prep['task'] == dict(task_number=8, instance_id='requests_7505', partition='train')
    assert prep['epoch_index'] == 2
    assert prep['bounded_attempt_index'] == prep['initial_completed_attempts'] == 5
    assert prep['pending_attempt_indices'] == [5]
    dispatch_proof_path = HERE/'baseline32k-large-grpo-cycle-continuation-CPU-source-proof-v8.json'
    dispatch_proof = json.loads(dispatch_proof_path.read_text())
    assert dispatch_proof['original_cli_main_bytecode_unchanged']
    assert dispatch_proof['original_capacity_service_request_identity_unchanged']
    assert dispatch_proof['original_parent_body_inverse_exact'] and dispatch_proof['original_handoff_body_inverse_exact']
    assert dispatch_proof['original_seed5_NOT_retried'] and dispatch_proof['retained_paid_attempt_indices'] == list(range(5))
    assert dispatch_proof['framework_GPU_Docker_service_calls'] == 0
    assert dispatch_proof['original_epoch0_or_epoch1_execution_exposed'] is False
    partial_review_path = HERE/'baseline32k-large-grpo-cycle-parent-partial-source-review-v2.json'
    partial_review = json.loads(partial_review_path.read_text())
    assert partial_review['passed'] and partial_review['source_review_passed']
    assert partial_review['root_authorized_once']
    assert partial_review['original_attempt_indices'] == [0, 1, 2, 3, 4]
    assert partial_review['pending_attempt_indices'] == [5]
    assert {key: prep['prior_partial_group'][key] for key in ('path', 'sha256')} == partial_review['actual_partial_group']
    assert prep['prior_partial_group']['source_admission'] == link(partial_review_path)
    assert prep['original_objective']['combined_context_tokens'] == 32768
    control = json.loads(Path(prep['actual_task8_grader_control']['path']).read_text())
    assert control['passed'] and control['results']['reference']['resolved']
    assert control['results']['reference']['pytest_exit_code'] == 0
    sys.path.insert(0, str(HERE))
    __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v7')
    __import__('baseline32k-large-grpo-cycle-collection-parent-v8')
    imported_sources = {str(Path(module.__file__).resolve()): sha(module.__file__)
        for module in tuple(sys.modules.values()) if getattr(module, '__file__', None)
        and Path(module.__file__).resolve().is_relative_to(HERE)}
    source_review = review({**prep['source_sha256'], **imported_sources, str(prep_path):sha(prep_path),
        str(Path(__file__).resolve()):sha(__file__),
        str(dispatch_proof_path):sha(dispatch_proof_path)},
        HERE/'baseline32k-large-grpo-original-collection-root-review-v8.json',
        'Continue original pending seed5 only; retain the independently audited paid0–4 prefix and failures. No reward, '
        'density, sampler, arithmetic or learner qualification inferred from admission.',
        current_owner_snapshot=owners, actual_counter_preflight=link(preflight_path),
        actual_counter_preflight_receipt=link(preflight_job/'receipt.json'),
        earned_full_model_content=link(content_path),
        actual_current_model_stat=actual, original_objective=prep['original_objective'],
        actual_prefix_review=link(partial_review_path),
        actual_capacity_route_proof=link(dispatch_proof_path),
        actual_prefix_reused=prep['prior_partial_group'], pending_attempt_indices=[5])
    actor = dict(prep, default_off=False, dispatch_admitted=True,
                 root_source_admission=source_review,
                 source_sha256={**prep['source_sha256'],**imported_sources,source_review['path']:source_review['sha256']})
    actor_path = HERE/(prefix+'admitted-plan-v8.json')
    write(actor_path, actor)
    builder = HERE/'baseline32k-large-grpo-cycle-collection-PREP-build-v8.py'
    subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),str(builder),
                    '--collector-plan',str(actor_path)],check=True,timeout=120)
    parent_path = HERE/'baseline32k-large-grpo-cycle-collection-PREP-v8.json'
    parent = json.loads(parent_path.read_text())
    assert parent['gpus'] == list(range(6)) and parent['cpu_threads'] == 26
    assert parent['timeout_seconds'] == 3600 and parent['max_ram_gib'] == 152
    for name in ('collection-parent-v8.py','collection-PREP-build-v8.py','counters-v2.py'):
        ast.parse((HERE/('baseline32k-large-grpo-cycle-'+name)).read_text())
    parent_review = review({**parent['source_sha256'],str(parent_path):sha(parent_path)},
        HERE/'baseline32k-large-grpo-exclusive-collection-root-review-v8.json',
        'Exclusive GPUs0–5; original21 CPU actor/summary/controller roles plus shared '
        'passive observer CPUs within26. All-six board telemetry and episode counters; '
        'startup/transition counter gaps remain unknown. No full-cycle result.',
        original_admission=link(actor_path), current_owner_snapshot=owners)
    admitted = dict(parent,default_off=False,dispatch_allowed=True,
        root_source_admission=parent_review,source_sha256={**parent['source_sha256'],
            str(parent_path):sha(parent_path),parent_review['path']:parent_review['sha256']})
    admitted_path = HERE/'baseline32k-large-grpo-cycle-collection-admitted-v8.json'
    write(admitted_path, admitted)
    fields = ('command','gpus','cpu_threads','worker_threads','max_ram_gib','timeout_seconds',
              'max_gpu_memory_mib','environment','kind','diagnostic_timing',
              'root_authorized_once','dispatch_allowed','decision')
    manifest = {key:admitted[key] for key in fields}
    manifest.update(label='baseline32k-large-grpo-TRAIN8-collection-v8',
        source_sha256={**admitted['source_sha256'],str(admitted_path):sha(admitted_path)})
    result = write(HERE/'baseline32k-large-grpo-collection-manifest-v8.json',manifest)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
