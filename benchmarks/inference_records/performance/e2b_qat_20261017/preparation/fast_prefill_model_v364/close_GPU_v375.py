"""Retain both terminal fast-prefill witnesses before independent auditing."""
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT / 'benchmarks/training_perf'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
sys.path.insert(0, str(CODE))
from gpu_queue import UUIDS
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_prefill_model_witness import CASES


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    assert sha(source) == sha(target) and source.stat().st_size == target.stat().st_size


def retain(arch):
    job, spec = read(HERE / f'{arch}_job_v374.json'), read(HERE / f'{arch}_spec_v374.json')
    queue = QUEUE / job['label']
    receipt, launch = read(queue / 'receipt.json'), read(queue / 'launch.json')
    record = BASE / f'runs_fast_prefill_MTP4_{arch}_timing_v374'
    record.mkdir(exist_ok=True)
    for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt'):
        copy(queue / name, record / name)
    for source, name in ((queue / 'sources', 'source_snapshots'), (queue / 'worker', 'worker')):
        for path in source.rglob('*'):
            if path.is_file():
                copy(path, record / name / path.relative_to(source))
    output = Path(spec['work']) / 'results'
    for path in output.rglob('*'):
        if path.is_file():
            copy(path, record / 'outputs' / path.relative_to(output))
    copy(Path(__file__), record / 'closure_source.py')
    assert launch['source_sha256'] == job['source_sha256']
    for path, digest in job['source_sha256'].items():
        assert sha(Path(path)) == digest and sha(queue / 'sources' / digest) == digest
    assert all(sha(Path(path)) == digest for path, digest in spec['source_sha256'].items())
    assert sha(Path(spec['overlay'])) == spec['overlay_sha256']
    actual = read(queue / 'worker/launch.json')['command']
    assert actual.count(f'type=bind,src={spec["overlay"]},dst={spec["overlay_destination"]},readonly') == 1
    assert actual[actual.index('--gpus') + 1] == 'device=' + UUIDS[spec['gpu']]
    phases = read(output / 'phases.json') if (output / 'phases.json').exists() else []
    result = read(output / 'results.json') if (output / 'results.json').exists() else None
    return dict(arch=arch, record=record, receipt=receipt, spec=spec, phases=phases,
        pins=len(job['source_sha256']), result=result)


def audit(saved):
    result, phases = saved['result'], saved['phases']
    for index, phase in enumerate(phases):
        enabled = index == 1
        assert phase['name'] == ('native_before', 'fast_prefill', 'native_after')[index]
        assert phase['enabled'] == enabled and len(phase['responses']) == 5
        validate_runtime(phase['runtime'], draft_tokens=4)
        policy = phase['policy']
        assert policy['installed'] and policy['enabled'] == policy['model_enabled'] == policy['runner_helper_installed'] == enabled
        assert policy['config_source_sha256'] == saved['spec']['overlay_sha256']
        assert policy['observer_source_sha256'] == sha(CODE / 'inference_adk_qat_fast_prefill_worker.py')
        assert policy['model_source_sha256'] == '16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3'
        assert (policy['counts']['calls'] > 0) == enabled
        assert (policy['counts']['reduced_calls'] > 0) == enabled
        if enabled:
            assert 0 < policy['counts']['selected_rows'] < policy['counts']['input_rows']
        prefill = phase['prefill_policy']
        assert prefill['installed'] and prefill['enabled'] and prefill['selected_calls'] > 0
        assert prefill['helper_sha256'] == sha(CODE / 'inference_adk_qat_prefill_reuse.py')
        for row, expected in zip(phase['responses'], CASES, strict=True):
            assert tuple(row[key] for key in ('case', 'cap', 'temperature', 'top_p')) == expected
            assert row['seed'] == 42 and row['generated_tokens'] == len(row['output_token_ids'])
            assert 8192 <= row['prompt_tokens'] and 0 <= row['cached_tokens'] < row['prompt_tokens']
            assert 0 < row['generated_tokens'] <= row['cap'] and row['prompt_tokens'] + row['generated_tokens'] <= 32768
            assert all(type(token) is int and token >= 0 for token in row['output_token_ids'])
            assert row['finish_reason'] in ('length', 'stop')
    comparison = None
    if result is not None:
        assert len(phases) == 3 and result['phases'] == phases
        assert result['GPU_UUID'] == UUIDS[saved['spec']['gpu']]
        assert result['native_MTP4_standard_verifier'] and result['enforce_eager'] and result['context_ceiling'] == 32768
        assert not result['committed_work_qualified'] and not result['task_quality_qualified'] and not result['useful_MFU_qualified']
        fields = ('case', 'cap', 'temperature', 'top_p', 'seed', 'prompt_tokens',
            'output_token_ids', 'generated_tokens', 'finish_reason')
        cases = []
        for before, candidate, after in zip(*(phase['responses'] for phase in phases), strict=True):
            native_equal = {key: before[key] == after[key] for key in fields}
            candidate_equal = {key: before[key] == candidate[key] for key in fields}
            cases.append(dict(case=before['case'], native_repeat_equal=native_equal,
                candidate_equal=candidate_equal, native_repeat_passed=all(native_equal.values()),
                candidate_passed=all(candidate_equal.values()),
                cached_tokens_equal=before['cached_tokens'] == candidate['cached_tokens'] == after['cached_tokens']))
        native = all(row['native_repeat_passed'] for row in cases)
        candidate = all(row['candidate_passed'] for row in cases)
        comparison = dict(passed=native and candidate, native_repeat_passed=native, candidate_passed=candidate,
            failure_category=None if native and candidate else
                ('native_repeat_unstable' if not native else 'candidate_output_or_stop_difference'), cases=cases)
        assert comparison == result['comparison'] and result['passed'] == (comparison['passed'] and result.get('timing_summary', {}).get('passed', True))
    receipt = saved['receipt']
    passed = bool(receipt['exit_code'] == 0 and not receipt['timed_out'] and result and comparison['passed'])
    return dict(architecture=saved['arch'], compatibility_witness_passed=passed,
        original_receipt=receipt, completed_phases=len(phases), source_pins_verified=saved['pins'],
        private_overlay_sha256=saved['spec']['overlay_sha256'], independent_comparison=comparison,
        native_constructor_and_model_reached=len(phases) > 0, installed_environment_modified=False,
        committed_work_qualified=False, task_quality_qualified=False, useful_MFU_qualified=False,
        scope='Both attempts/partial phases retained before auditing. Independently check exact private overlay '
            'mount, original source pins, native MTP runtime/standard verifier, actual reduced target rows, '
            'original controls and native repetition separately from candidate IDs/stops. No FP64/model '
            'accuracy, complete32K occupancy, graphs/DP6, speed or useful-MFU qualification.')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    saved = [retain(arch) for arch in ('sm120', 'sm89')]
    reports = [audit(row) for row in saved]
    for row, report in zip(saved, reports, strict=True):
        with (row['record'] / 'closed_audit_v375.json').open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
    with (HERE / 'closed_audit_v375.json').open('x') as stream:
        stream.write(json.dumps(dict(compatibility_witness_passed=all(row['compatibility_witness_passed'] for row in reports),
            per_architecture=reports, full_serving_trial_admitted=False), indent=2) + '\n')
    print(json.dumps([dict(architecture=row['architecture'], passed=row['compatibility_witness_passed'],
        completed_phases=row['completed_phases'], exit_code=row['original_receipt']['exit_code'],
        comparison=row['independent_comparison']['failure_category'] if row['independent_comparison'] else 'incomplete') for row in reports]))
