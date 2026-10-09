"""Actual retained rank-schema regression and inverse proof; no GPU or dispatch."""
import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import time
import e2b_sft_AV_current_bandwidth_resume_20261008_readout_v3 as repair

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original CPU110s regression bound')))
    signal.alarm(110)
    assert len(os.sched_getaffinity(0)) == 1 and not os.environ.get('CUDA_VISIBLE_DEVICES')
    repair.route.prepared()
    prior = repair.route.prior
    original = inspect.getsource(prior.analyze)
    changed = repair.source_delta(original)
    inverse = changed.replace(repair.AFTER, repair.BEFORE, 1)
    checks = ['Single exact raw-rank check substitution', 'Byte-exact inverse restores every original admission/runtime/trajectory/counter gate']
    assert inverse == original
    cpu = prior.read(HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-admitted-plan-v3.json')
    job = Path(cpu['operation']['job'])
    gpu = prior.read(cpu['operation']['plan']['path'])
    source = (job / 'sources' / gpu['source_sha256'][gpu['sft_worker']]).read_text()
    result = prior.read(job / 'worker/result.json')
    for rank in range(6):
        raw = prior.read(job / f'worker/rank{rank}.json')
        merged = result['per_rank'][rank]
        repair.original_rank_writer(raw, merged, rank, source)
        checks.append(f'Actual rank{rank} exact original schema/rank/ENTIRE rows')
        for name, mutation in (
            ('extra raw metadata', lambda value: value.update(extra=1)),
            ('missing rows', lambda value: value.pop('rows')),
            ('wrong rank', lambda value: value.update(rank=(rank + 1) % 6)),
            ('changed entire row gradient hash', lambda value: value['rows'][1].update(gradient_sha256='0' * 64)),
        ):
            mutated = copy.deepcopy(raw)
            mutation(mutated)
            try:
                repair.original_rank_writer(mutated, merged, rank, source)
            except (ValueError, KeyError):
                checks.append(f'Actual rank{rank} negative: {name}')
            else:
                raise AssertionError(name)
    try:
        repair.original_rank_writer(raw, merged, rank, source.replace(repair.WRITER, repair.WRITER + ' changed'))
    except ValueError:
        checks.append('Reject changed archived original writer seam')
    else:
        raise AssertionError('writer seam')
    namespace = {**vars(prior), 'original_rank_writer': repair.original_rank_writer}
    exec(compile(changed, str(Path(repair.__file__).resolve()) + ':actual_regression', 'exec'), namespace)
    report = namespace['analyze'](job, cpu)
    checks.append('Actual retained full source/queue/native100parameter/all12trajectory/runtime/all6counter gates pass')
    payload = dict(status='ACTUAL_RETAINED_READER_REGRESSION_PASS', checks=checks, check_count=len(checks),
        original_analyze_sha256=hashlib.sha256(original.encode()).hexdigest(),
        candidate_analyze_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        inverse_analyze_sha256=hashlib.sha256(inverse.encode()).hexdigest(),
        archived_original_SFT_sha256=gpu['source_sha256'][gpu['sft_worker']],
        exact_original_writer_seam=repair.WRITER,
        GPU_job_manifest_sha256=cpu['operation']['manifest']['sha256'],
        GPU_job_plan_sha256=cpu['operation']['plan']['sha256'],
        old_CPU_AP_sha256=prior.sha(HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-admitted-plan-v3.json'),
        actual_data_status=report['status'], simultaneous_all6_device_capture=report['simultaneous_all6_device_capture'],
        final_root_CPU_APv4_admission_pending=True, GPU_calls=0, framework_imports=0,
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
    with args.output.resolve().open('x') as stream:
        json.dump(payload, stream, indent=2)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(status=payload['status'], checks=len(checks), seconds=payload['CPU_resources']['wall_seconds'])))


if __name__ == '__main__':
    main()
