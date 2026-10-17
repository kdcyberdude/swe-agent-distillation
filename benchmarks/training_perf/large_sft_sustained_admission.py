"""Fail-closed CPU quality/cost gate before an unchanged sustained controller.

quality_admission supplies native_job, candidate_job, candidate_plan_sha256 and
source_sha256 pins for this wrapper, recovery, variant/original readers, runner
and cost policy. New successful controls also require native_plan_sha256.
Explicit pilot paths avoid future job-name assumptions.
Optional cost_review pins a reviewed outlier decision to one exact sustained job.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

try:
    from . import large_sft_control_recovery as recovery
    from . import large_sft_quality_variant_pair as quality
    from . import large_sft_run as runner
except ImportError:
    import large_sft_control_recovery as recovery
    import large_sft_quality_variant_pair as quality
    import large_sft_run as runner

original = quality.original
HERE = Path(__file__).resolve().parent
COST_POLICY = HERE / 'research/large_sft_mfu_20261013/sustained_cost_admission_policy_v2.json'
COST_POLICY_SHA = 'b2bfccfd5c501bd82686011959dc314be7e78d189210a7f40c992d940ae6c412'


def read(path):
    path = Path(path)
    original.require(path.is_file() and path.stat().st_size <= 32 * 2**20,
                     'Missing or oversized admission metadata: ' + str(path))
    return json.loads(path.read_text())


def required_paths():
    return tuple(p.resolve() for p in (Path(__file__), Path(recovery.__file__),
        Path(quality.__file__), Path(original.__file__), Path(runner.__file__))) + (COST_POLICY,)


def verify(plan, plan_path, output):
    admission = plan['quality_admission']
    job = Path(plan['queue_directory']).resolve()
    original.require(plan['mode'] == 'sustained' and plan['plan_path'] == str(plan_path)
                     and output.name == 'worker' and output.parent.resolve() == job,
                     'Exact sustained plan/queue output required')
    native_job, candidate_job = (Path(admission[key]).resolve() for key in ('native_job', 'candidate_job'))
    original.require(candidate_job != native_job, 'Distinct explicit native/candidate jobs required')
    manifest, launch = read(job / 'job.json'), read(job / 'launch.json')
    original.require(manifest['label'] == plan['job_label'] and manifest['gpus'] == launch['gpus'] == list(range(6))
                     and launch['job_sha256'] == original.sha(job / 'job.json')
                     and manifest['source_sha256'] == launch['source_sha256']
                     and manifest['source_sha256'].get(str(plan_path)) == original.sha(plan_path),
                     'Live all-six queue/plan source join failed')
    for path in required_paths():
        name = str(path)
        digest = admission['source_sha256'].get(name)
        original.require(digest and digest == original.sha(path) == plan['source_sha256'].get(name)
                         == manifest['source_sha256'].get(name)
                         and original.sha(job / 'sources' / digest) == digest,
                         'Admission source/archive pin mismatch: ' + name)
    original.require(admission['source_sha256'][str(COST_POLICY)] == COST_POLICY_SHA,
                     'Predeclared cost policy changed')
    policy = read(job / 'sources' / COST_POLICY_SHA)
    original.require(policy['declared_before_candidate_pilot_outcome_review'] is True
                     and policy['automatic_dispatch_review_trigger']['maximum_local_parameter_RMS_relative_difference'] == 0.02,
                     'Predeclared 2% raw-RMS cost review trigger required')
    receipt = read(candidate_job / 'receipt.json')
    original.require(receipt.get('exit_code') == 0 and receipt.get('finished_utc')
                     and receipt.get('label') == candidate_job.name,
                     'Successfully closed exact candidate required; no waiting')
    return admission, policy


def gradient_review(native, candidate, report):
    for run in (native, candidate):
        rows = run['gradients']
        original.require(len(rows) == 6 and all(len(rank) == 3 and all(
            len(update['parameters']) == 220 for update in rank) for rank in rows),
            'All raw local-gradient diagnostics required')
    deviations = report['raw_gradient_diagnostics']['largest_rms_relative_differences']
    original.require(len(deviations) == 24 and all(math.isfinite(row['rms_relative_difference'])
        and 0 <= row['rms_relative_difference'] <= 1 for row in deviations),
        'Complete finite worst raw RMS diagnostics required')
    worst = max(row['rms_relative_difference'] for row in deviations)
    return dict(maximum_local_RMS_relative_difference=worst, review_trigger=0.02,
                review_required=worst > 0.02, scope='Separate cost review trigger; original quality gates unchanged')


def comparison_digest(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def reviewed_cost_admission(plan, admission, comparison, gradient):
    """Accept a pinned root review for this exact pilot and one sustained job."""
    evidence = admission.get('cost_review')
    if evidence is None:
        return None
    path, digest = Path(evidence['path']), evidence['sha256']
    job = Path(plan['queue_directory'])
    manifest = read(job / 'job.json')
    original.require(path.is_absolute() and digest == original.sha(path)
                     == plan['source_sha256'].get(str(path))
                     == manifest['source_sha256'].get(str(path))
                     == original.sha(job / 'sources' / digest),
                     'Raw-gradient cost review source/archive pin mismatch')
    review = read(job / 'sources' / digest)
    original.require(review['schema'] == 'large_sft_raw_gradient_cost_review_v1'
                     and review['native_job'] == admission['native_job']
                     and review['candidate_job'] == admission['candidate_job']
                     and review['candidate_plan_sha256'] == admission['candidate_plan_sha256']
                     and review['sustained_job_label'] == plan['job_label']
                     and review['quality_comparison_sha256'] == comparison_digest(comparison)
                     and review['maximum_local_RMS_relative_difference'] == gradient['maximum_local_RMS_relative_difference']
                     and review['original_quality_gates_unchanged'] is True
                     and review['admit_one_sustained_run'] is True
                     and isinstance(review['rationale'], str) and review['rationale'].strip(),
                     'Raw-gradient cost review does not match exact pilot evidence and sustained job')
    return dict(path=str(path), sha256=digest, review=review)


def admit(plan_path, output):
    plan_path, output = Path(plan_path).absolute(), Path(output).absolute()
    plan = read(plan_path)
    receipt_path = Path(plan['queue_directory']) / 'quality-admission.json'
    original.require(not receipt_path.exists(), 'Retain prior quality admission receipt')
    report = dict(schema='large_sft_sustained_admission_v1', passed=False,
                  cost_admission_policy_sha256=COST_POLICY_SHA, pilot_pass_claimed_before_reading=False)
    try:
        admission, policy = verify(plan, plan_path, output)
        if Path(admission['native_job']).resolve().name == recovery.LABEL:
            native = recovery.load_native(admission['native_job'])
        else:
            native = original.load_job(admission['native_job'], 'native')
            native_digest = admission['native_plan_sha256']
            original.require(native['plan']['attention'] == 'native'
                             and native['source_sha256'].get(native['plan']['plan_path']) == native_digest
                             and original.sha(Path(admission['native_job']) / 'sources' / native_digest) == native_digest,
                             'Expected successful native plan identity changed')
        candidate = original.load_job(admission['candidate_job'], plan['attention'])
        pilot = candidate['plan']
        digest = admission['candidate_plan_sha256']
        original.require(candidate['source_sha256'].get(pilot['plan_path']) == digest
                         and original.sha(Path(admission['candidate_job']) / 'sources' / digest) == digest
                         and pilot['attention'] == plan['attention'], 'Expected candidate plan/variant identity changed')
        sustained_pins = read(Path(plan['queue_directory']) / 'job.json')['source_sha256']
        for name, source_digest in candidate['source_sha256'].items():
            if name.endswith('.py'):
                original.require(plan['source_sha256'].get(name) == sustained_pins.get(name) == source_digest
                                 and original.sha(name) == source_digest
                                 and original.sha(Path(plan['queue_directory']) / 'sources' / source_digest) == source_digest,
                                 'Candidate runtime Python source differs from sustained: ' + name)
        for key in ('checkpoint_identity', 'inputs', 'GPU_UUIDs'):
            original.require(pilot[key] == plan[key], 'Sustained workload differs in ' + key)
        a, b = (dict(value['operation']) for value in (pilot, plan))
        for key in ('optimizer_steps', 'minimum_training_seconds'):
            a.pop(key); b.pop(key)
        original.require(a == b, 'Sustained operation differs beyond stopping schedule')
        comparison = quality.compare(native, candidate)
        report['quality_report'] = comparison
        report['cost_admission_policy'] = policy
        report['gradient_review'] = gradient_review(native, candidate, comparison)
        reviewed = None
        if comparison['short_endpoint_passed'] is True and report['gradient_review']['review_required']:
            reviewed = reviewed_cost_admission(plan, admission, comparison, report['gradient_review'])
        report['raw_gradient_cost_review'] = reviewed
        report['passed'] = comparison['short_endpoint_passed'] is True and (
            not report['gradient_review']['review_required'] or reviewed is not None)
    except (ValueError, KeyError, OSError, TypeError) as error:
        report['error'] = f'{type(error).__name__}: {error}'
    with receipt_path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    original.require(report['passed'], 'Quality/cost admission failed before sustained CUDA; inspect ' + str(receipt_path))
    return runner.controller(plan_path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    admit(args.plan, args.output)


if __name__ == '__main__':
    main()
