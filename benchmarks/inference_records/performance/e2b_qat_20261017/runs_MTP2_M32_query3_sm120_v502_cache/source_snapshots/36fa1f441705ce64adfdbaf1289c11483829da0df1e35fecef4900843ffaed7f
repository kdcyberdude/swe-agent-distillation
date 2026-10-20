"""Retain both q5 witnesses, including failures, and independently audit results."""
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
from uuid import UUID

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT / 'benchmarks/training_perf'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
sys.path.insert(0, str(CODE))
from gpu_queue import UUIDS
from inference_adk_flops import coefficients
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_prefill_model_witness import CASES
from inference_adk_qat_spec_witness import reconcile


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    assert sha(source) == sha(target) and source.stat().st_size == target.stat().st_size


def retain(arch):
    manifest, spec = read(HERE / f'{arch}_job.json'), read(HERE / f'{arch}_spec.json')
    queue = QUEUE / manifest['label']
    receipt, launch = read(queue / 'receipt.json'), read(queue / 'launch.json')
    record = BASE / f'runs_MTP2_M32_query3_{arch}_v502_cache'
    record.mkdir(exist_ok=True)
    for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt'):
        copy(queue / name, record / name)
    for source, name in ((queue / 'sources', 'source_snapshots'), (queue / 'worker', 'worker')):
        for path in source.rglob('*'):
            if path.is_file():
                copy(path, record / name / path.relative_to(source))
    output = Path(spec['work']) / 'results'
    raw = []
    for path in output.rglob('*'):
        if path.is_file():
            if path.is_relative_to(output / 'step_work'):
                raw.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
            else:
                copy(path, record / 'outputs' / path.relative_to(output))
    copy(Path(__file__), record / 'closure_source.py')
    assert manifest['source_sha256'] == launch['source_sha256']
    for path, digest in manifest['source_sha256'].items():
        assert sha(queue / 'sources' / digest) == digest and sha(path) == digest
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    return dict(arch=arch, record=record, receipt=receipt, raw=raw, spec=spec,
        pins=len(manifest['source_sha256']),
        result=read(output / 'results.json') if (output / 'results.json').exists() else None)


def audit(saved):
    result, arch = saved['result'], saved['arch']
    comparison, accounting = None, None
    if result is not None:
        assert result['GPU_UUID'] == UUIDS[saved['spec']['gpu']]
        assert result['native_runner'] == 'V2' and result['async_scheduling'] and result['enforce_eager']
        assert result['draft_tokens'] == 2 and result['max_num_seqs'] == 128
        assert not result['task_accuracy_qualified'] and not result['useful_MFU_qualified']
        assert result['query3_helper_sha256'] == sha(CODE / 'inference_adk_qat_query3_tile.py')
        selected = read(HERE.parent / 'query3_M32_range_v502_cache/shortlist_v502_cache.json')['qualified_context_counts'][arch]
        assert result['selection_sha256'] == sha(HERE.parent / 'query3_M32_range_v502_cache/shortlist_v502_cache.json')
        phases = result['phases']
        assert [phase['name'] for phase in phases] == ['M32_before', 'query3', 'M32_after']
        for phase, enabled in zip(phases, (False, True, False), strict=True):
            validate_runtime(phase['runtime'], draft_tokens=2)
            prefill, policy = phase['prefill_policy'], phase['query3_policy']
            assert prefill['installed'] and prefill['enabled'] and prefill['selected_calls'] > 0
            assert prefill['helper_sha256'] == sha(CODE / 'inference_adk_qat_prefill_reuse.py')
            assert phase['enabled'] == enabled and policy['installed'] and policy['enabled'] == enabled
            assert policy['prefill_enabled'] and policy['qualified_context_counts'] == selected
            assert policy['helper_sha256'] == result['query3_helper_sha256']
            assert policy['selection_sha256'] == result['selection_sha256']
            assert policy['policy_source_sha256'] == sha(CODE / 'inference_adk_qat_query3_policy.py')
            assert policy['worker_source_sha256'] == sha(CODE / 'inference_adk_qat_mtp_query3_worker.py')
            assert policy['capability'] == {'sm120': [12, 0], 'sm89': [8, 9]}[arch]
            assert UUID(policy['actual_UUID'].removeprefix('GPU-')) == UUID(result['GPU_UUID'].removeprefix('GPU-'))
            active = bool(enabled)
            assert policy['effective_enabled'] == active
            assert (policy['selected_calls'] > 0) == active
            counts = {int(count): total for count, total in policy['selected_context_counts'].items()}
            assert set(counts).issubset(selected) and sum(counts.values()) == policy['selected_calls']
            assert (120 in counts) == active
            responses = phase['responses']
            assert len(responses) == 125 and responses[0]['cached_tokens'] == 0 and responses[4]['cached_tokens'] > 0
            for index, row in enumerate(responses):
                expected = (*CASES[index], False) if index < 5 else (f'query3_batch_{index - 5:03}', 512, 0., 1., True)
                assert tuple(row[field] for field in ('case', 'cap', 'temperature', 'top_p', 'ignore_eos')) == expected
                assert row['seed'] == 42 and row['phase'] == phase['name']
                assert row['generated_tokens'] == len(row['output_token_ids']) and 0 < row['generated_tokens'] <= row['cap']
                assert row['finish_reason'] in ('length', 'stop')
                assert all(type(token) is int and token >= 0 for token in row['output_token_ids'])
                if row['ignore_eos']:
                    assert row['generated_tokens'] == 512 and row['finish_reason'] == 'length'
        fields = ('case', 'cap', 'temperature', 'top_p', 'seed', 'ignore_eos', 'prompt_tokens',
            'output_token_ids', 'generated_tokens', 'finish_reason')
        cases = []
        for before, candidate, after in zip(*(phase['responses'] for phase in phases), strict=True):
            native_equal = {key: before[key] == after[key] for key in fields}
            candidate_equal = {key: before[key] == candidate[key] for key in fields}
            cases.append(dict(case=before['case'], native_repeat_equal=native_equal, candidate_equal=candidate_equal,
                native_repeat_passed=all(native_equal.values()), candidate_passed=all(candidate_equal.values()),
                cached_tokens_equal=before['cached_tokens'] == candidate['cached_tokens'] == after['cached_tokens']))
        native_passed = all(row['native_repeat_passed'] for row in cases)
        candidate_passed = all(row['candidate_passed'] for row in cases)
        comparison = dict(passed=native_passed and candidate_passed, native_repeat_passed=native_passed,
            candidate_passed=candidate_passed, cases=cases,
            failure_category=None if native_passed and candidate_passed else
                ('native_repeat_unstable' if not native_passed else 'candidate_output_or_stop_difference'))
        assert comparison == result['comparison'] and result['passed'] == comparison['passed']
        assert result['responses'] == [row for phase in phases for row in phase['responses']]
        assert len(saved['raw']) == 1 and saved['raw'][0]['sha256'] == result['retained_ledger']['raw_sha256']
        active = saved['record'] / 'outputs/active_step_work'
        paths = list(active.glob('*.jsonl'))
        assert len(paths) == 1 and sha(paths[0]) == result['retained_ledger']['active_sha256']
        with paths[0].open() as stream:
            header = json.loads(next(stream))
        assert header['speculation'] == 'mtp2' and header['async_scheduling']
        for field, name in (('source_sha256', 'inference_adk_qat_mtp_scheduler.py'),
                ('committed_position_source_sha256', 'inference_adk_qat_spec_scheduler.py'),
                ('storage_source_sha256', 'inference_adk_qat_mmap_scheduler.py')):
            assert header[field] == sha(CODE / name)
        config = Path(saved['spec']['model']) / 'config.json'
        assert sha(config) == header['checkpoint_config_sha256'] == result['config_sha256']
        accounting = reconcile(active, result['responses'], coefficients(read(config)))
        assert accounting == result['reconciliation'] and accounting['completed_requests'] == 375
    receipt = saved['receipt']
    passed = bool(receipt['exit_code'] == 0 and not receipt['timed_out'] and result
        and result['passed'] and comparison['passed'] and accounting)
    return dict(architecture=arch, witness_passed=passed, original_receipt=receipt,
        source_pins_verified=saved['pins'], raw_ledgers=saved['raw'],
        fresh_comparison=comparison, fresh_reconciliation=accounting,
        task_accuracy_qualified=False, useful_MFU_qualified=False,
        scope='Retain both terminal attempts before independent auditing. Recheck native repetition separately '
            'from candidate equality, every original control/additional diagnostic, actual architecture/count dispatch, '
            'native MTP2/M32 sources/runtime and all375 emitted/cache/target-work records. '
            'No task quality, ADK performance, graph/DP6 or sustained qualification.')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    saved = [retain(arch) for arch in ('sm120', 'sm89')]
    reports = [audit(row) for row in saved]
    for row, report in zip(saved, reports, strict=True):
        with (row['record'] / 'closed_audit_v502_cache.json').open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
    with (HERE / 'closed_audit_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(dict(witness_passed=all(row['witness_passed'] for row in reports),
            per_architecture=reports, task_accuracy_qualified=False, serving_trial_admitted=False), indent=2) + '\n')
    print(json.dumps([dict(architecture=row['architecture'], passed=row['witness_passed'],
        accounting=row['fresh_reconciliation'],
        failure_category=row['fresh_comparison']['failure_category'] if row['fresh_comparison'] else 'no_complete_result')
        for row in reports]))
