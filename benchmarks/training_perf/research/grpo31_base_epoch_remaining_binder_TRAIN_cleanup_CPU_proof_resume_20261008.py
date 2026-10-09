"""Actual original cleanup body with passive task#6 Docker inventory fixtures."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import tempfile
import time

import grpo31_base_epoch_remaining_binder_TRAIN_cleanup_resume_20261008 as worker

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    test_source = HERE.parents[2] / 'grpo_workstation_lab/tests/test_real5_cleanup_v1.py'
    spec = importlib.util.spec_from_file_location('_original_passive_Docker_fixture', test_source)
    fixtures = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixtures)
    Cleanup = worker.prepared_cleanup(); checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    with tempfile.TemporaryDirectory(prefix='grpo31-base-remaining-TRAIN-cleanup-proof-') as temporary:
        run = Path(temporary) / 'attempt_00_seed_2026092900'; run.mkdir()
        docker = fixtures.FakeDocker(run); docker.items[docker.owned]['Name'] = '/agent-123-rich_3882'
        first = Cleanup(docker)(run)
        check('real original body removes only exact owned mount', first['removed'] == [docker.owned] and docker.unrelated in docker.items)
        check('real original repeated reconciliation is idempotent', Cleanup(docker)(run)['owned_before'] == [] and len(docker.actions) == 2)
        docker = fixtures.FakeDocker(run); docker.items[docker.owned]['Name'] = '/verify-123-rich_3882'
        docker.items[docker.owned]['Mounts'][0]['Source'] = str(run / 'other')
        try: Cleanup(docker)(run)
        except ValueError as error: check('rich task ambiguous mount fails closed', 'ambiguous attempt mount' in str(error) and docker.actions == [])
        else: raise AssertionError('Ambiguous task#6 mount accepted')
        docker = fixtures.FakeDocker(run); docker.items[docker.owned]['Name'] = '/agent-123-rich_3882'; docker.auto_remove_on_stop = True
        receipt = Cleanup(docker)(run)
        check('original stop auto-remove race remains supported', receipt['auto_removed'] == [docker.owned] and receipt['removed'] == [] and docker.unrelated in docker.items)
        docker = fixtures.FakeDocker(run)
        try: Cleanup(docker)(run.parent)
        except ValueError as error: check('foreign attempt scope causes no passive Docker action', 'exact attempt' in str(error) and docker.actions == [])
        else: raise AssertionError('Foreign scope accepted')
    result = {'schema': 'grpo31_TRAIN_rich3882_scoped_cleanup_CPU_proof_v1', 'status': 'PASS',
        'check_count': len(checks), 'checks': checks, 'original_AST_inverse_exact_except_task_name': True,
        'scope': 'Passive command fixtures only; no Docker daemon, rollout, actual outcomes or controller lifecycle exercised.',
        'Docker_GPU_HTTP_framework_calls': 0, 'dispatch_admitted': False,
        'worker': {'path': str(Path(worker.__file__).resolve()), 'sha256': hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest()},
        'proof_source': {'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    output = HERE / 'grpo31-base-remaining-independent-TRAIN-cleanup-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'checks': len(checks), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
