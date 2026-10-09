"""CPU-only actual reader admission body on a synthetic closed-archive fixture."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time

import e2b_next_TRAIN_summary_projection_pending4_resume_20261008 as worker
import e2b_next_TRAIN_summary_projection_pending4_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    worker.require(not args.output.exists() and os.sched_getaffinity(0) == {45}
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Fresh CPU45/noCUDA archive proof required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Archive proof110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    checks = []
    def passed(name, condition):
        worker.require(condition, name); checks.append(name)
    def rejected(name, operation):
        try:
            operation()
        except (ValueError, RuntimeError, KeyError, FileNotFoundError):
            checks.append(name)
        else:
            raise ValueError('Negative fixture passed: ' + name)
    def write(path, value):
        path.write_text(json.dumps(value, sort_keys=True))
    def ref(path):
        return {'path': str(path), 'sha256': worker.sha(path)}
    actual = reader.prepared().admitted
    with tempfile.TemporaryDirectory(prefix='e2b-pending4-archive-CPU-') as tmp:
        directory = Path(tmp)
        prep = json.loads((HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-preparation-v2.json').read_text())
        # Source archive is a bounded parser fixture. No real queue receipt or root admission is asserted.
        prep['source_sha256'] = {str(Path(worker.__file__)): worker.sha(worker.__file__)}
        pfile = directory / 'preparation.json'; write(pfile, prep)
        review = directory / 'root-review.json'; write(review, {'fixture_not_actual_root_authorization': True})
        cpufile = directory / 'CPU-preparation.json'; write(cpufile, {'fixture': True})
        root_sources = {str(review): worker.sha(review), str(cpufile): worker.sha(cpufile)}
        executed = copy.deepcopy(prep)
        executed.update(default_off=False, dispatch_admitted=True, hold_reason=None,
            root_source_admission=ref(review), source_sha256={**prep['source_sha256'], str(pfile): worker.sha(pfile), **root_sources})
        afile = directory / 'admitted.json'; write(afile, executed)
        manifest = json.loads((HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-manifest-preparation-v2.json').read_text())
        manifest.update(label='CPU_fixture_pending4_archive', dispatch_allowed=True,
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--plan', str(afile), '--output', '{output}', '--run'],
            source_sha256={**executed['source_sha256'], str(afile): worker.sha(afile)})
        mfile = directory / 'manifest.json'; write(mfile, manifest)
        job = directory / manifest['label']; job.mkdir()
        (job / 'sources').mkdir(); (job / 'worker').mkdir()
        write(job / 'job.json', manifest)
        for source, digest in manifest['source_sha256'].items():
            target = job / 'sources' / digest
            if not target.exists(): target.write_bytes(Path(source).read_bytes())
        command = [part.replace('{output}', str(job / 'worker')) for part in manifest['command']]
        uuid = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
        launch = {'job_sha256': worker.sha(mfile), 'source_sha256': manifest['source_sha256'], 'command': command,
            'gpus': [0], 'uuids': [uuid], 'cores': [0,1,2,3,4], 'environment': {'CUDA_VISIBLE_DEVICES': uuid,
                'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}}
        receipt = {'label': manifest['label'], 'command': command, 'gpus': [0], 'reason': 'completed',
            'exit_code': 0, 'timed_out': False, 'wall_seconds': 1.}
        write(job / 'launch.json', launch); write(job / 'receipt.json', receipt)
        write(job / 'worker/executed-plan.json', executed)
        plan = {'expected_job_label': manifest['label'], 'operation': {'preparation': ref(pfile), 'admitted_plan': ref(afile),
            'manifest': ref(mfile), 'job': str(job), 'root_metadata': {'root_source_admission': ref(review)},
            'root_source_admission': ref(review), 'root_sources': root_sources}}
        observed = actual(plan)
        passed('actual_new_reader_admission_accepts_exact_fixture_worker_archive', observed[0] == job and observed[3] == receipt)
        write(job / 'receipt.json', {**receipt, 'exit_code': 1})
        passed('actual_new_reader_admission_accepts_closed_failed_job_without_earning_reward', actual(plan)[3]['exit_code'] == 1)
        write(job / 'receipt.json', receipt)
        for name, change in [('wrong_GPU', {'gpus': [1]}), ('wrong_core_count', {'cores': [0,1,2,3]}),
            ('wrong_UUID', {'uuids': ['foreign']}), ('wrong_argv_worker', {'command': [*command[:1], str(worker.prior.__file__), *command[2:]]})]:
            write(job / 'launch.json', {**launch, **change})
            rejected(name+'_rejected_by_actual_reader_admission', lambda: actual(plan))
        write(job / 'launch.json', launch)
        for name, change in [('timeout', {'timed_out': True}), ('over_budget', {'wall_seconds': 1321.}),
            ('resource_violation', {'resource_violation': 'fixture'}), ('unclosed_failure', {'reason': 'killed'})]:
            write(job / 'receipt.json', {**receipt, **change})
            rejected(name+'_rejected_by_actual_reader_admission', lambda: actual(plan))
        write(job / 'receipt.json', receipt)
        archived_worker = job / 'sources' / worker.sha(worker.__file__)
        saved = archived_worker.read_bytes(); archived_worker.write_bytes(saved+b'\n#fixture corruption\n')
        rejected('actual_archived_source_corruption_rejected', lambda: actual(plan))
        archived_worker.write_bytes(saved)
        wrong = copy.deepcopy(plan); wrong['operation']['root_metadata'] = {}
        rejected('root_metadata_drift_rejected', lambda: actual(wrong))
        passed('fixture_repaired_exact_admission_passes', actual(plan)[3] == receipt)
    passed('no_Torch_GPU_HTTP_Docker_service_calls', 'torch' not in sys.modules)
    report = {'schema': 'e2b_pending4_projection_archive_CPU_proof_v1', 'status': 'PASS',
        'checks_passed': len(checks), 'checks': checks,
        'source_sha256': {str(path): worker.sha(path) for path in (Path(__file__), Path(worker.__file__),
            Path(reader.__file__), reader.ORIGINAL)},
        'synthetic_archive_is_not_actual_queue_receipt_or_authorization_or_earned_reward': True,
        'actual_pending_episode_or_K6_or_quality_qualified': False, 'GPU_HTTP_Docker_service_calls': 0,
        'CPU': {'wall_seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    worker.require(report['CPU']['wall_seconds'] <= 110 and report['CPU']['peak_RSS_bytes'] <= 2*2**30, 'CPU resource cap exceeded')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks_passed': len(checks), 'CPU': report['CPU']}))


if __name__ == '__main__':
    main()
