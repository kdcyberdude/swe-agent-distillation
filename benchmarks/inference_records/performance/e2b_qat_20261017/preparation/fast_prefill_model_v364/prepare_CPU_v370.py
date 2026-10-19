"""Retain CPU367 and derive the regression for nullable warm-up metadata."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    old = read(HERE / 'CPU_job_v367.json')
    queued = QUEUE / old['label']
    assert read(queued / 'receipt.json')['exit_code'] == 0
    assert read(queued / 'worker/report.json')['passed']
    assert all(sha(queued / 'sources' / digest) == digest for digest in old['source_sha256'].values())
    retained = HERE.parents[1] / 'runs_fast_prefill_import_CPU_v367'
    retained.mkdir(exist_ok=False)
    for path in queued.rglob('*'):
        if path.is_file():
            target = retained / path.relative_to(queued)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            assert sha(path) == sha(target)
    parent = CODE / 'inference_adk_qat_fast_prefill_normalized_import_cpu.py'
    original = parent.read_text()
    before = "        def failing_forward(*args,**kwargs):"
    extra = '''        # Native autotuning metadata uses None for both selection fields.
        metadata.num_logits_indices = None
        metadata.logits_indices_padded = None
        assert fast.observed(dummy,None,positions) is sentinel_forward
        assert fast._COUNTS == dict(calls=2,reduced_calls=1,input_rows=17,selected_rows=3,padded_cross_rows=4)
'''
    edits = [
        ('inference_adk_qat_fast_prefill_normalized_import_cpu.py', 'inference_adk_qat_fast_prefill_warmup_import_cpu.py'),
        ('fast_prefill_import_CPU_v367', 'fast_prefill_import_CPU_v370'),
        ('e2b-fast-prefill-import-CPU-v367', 'e2b-fast-prefill-import-CPU-v370'),
        (before, extra + before),
        ("assert fast._COUNTS['calls']==1", "assert fast._COUNTS['calls']==2"),
        ('fast_forward_fixture_passed=True,fast_policy=policy,',
         'fast_forward_fixture_passed=True,nullable_warmup_fixture_passed=True,fast_policy=policy,'),
    ]
    derived = original
    for before, after in edits:
        assert before in derived
        derived = derived.replace(before, after)
    restored = derived
    for before, after in reversed(edits):
        restored = restored.replace(after, before)
    assert restored == original
    ast.parse(derived)
    worker = CODE / 'inference_adk_qat_fast_prefill_warmup_import_cpu.py'
    with worker.open('x') as stream:
        stream.write(derived)
    write(HERE / 'warmup_observer_derivation_v370.json', dict(passed=True, exact_inverse=True,
        parent_sha256=sha(parent), derived_sha256=sha(worker), edits=edits,
        root_cause='V368 observer compared native warm-up num_logits_indices=None with an integer. '
            'Native model forward had already returned successfully. Count successful calls but no selected '
            'rows for this unselected warm-up metadata. No model/proposal/verifier arithmetic changes.',
        prior_attempts_retained=True, CPU367_retained=str(retained)))
    old['source_sha256'].update({str(path): sha(path) for path in (
        Path(__file__), worker, CODE / 'inference_adk_qat_fast_prefill_worker.py',
        HERE / 'warmup_observer_derivation_v370.json', HERE / 'closed_audit_v369.json')})
    old.update(label='adk-e2b-qat-fast-prefill-warmup-import-CPU-20261019-v370',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--output', '{output}'],
        decision='CPU-only actual-image regression for V368 observer failure: nullable native warm-up '
            'selection fields, original selected-row counts, exact forwarding and failure propagation. '
            'Reuse unchanged native MTP/M32 source/import guards. No weights, GPU or model arithmetic; '
            '1CPU/6GiB/300s whole. Previous attempts and CPU367 snapshots retained.')
    assert all(sha(path) == digest for path, digest in old['source_sha256'].items())
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(old)
    write(HERE / 'CPU_job_v370.json', old)
    print(json.dumps(dict(prepared=True, source_pins=len(old['source_sha256']))))
