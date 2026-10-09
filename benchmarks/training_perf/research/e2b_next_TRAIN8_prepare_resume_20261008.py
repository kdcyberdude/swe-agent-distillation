"""CPU-only task8 reset/route regression and held original six-collector packet."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tarfile
import tempfile
import time

import e2b_next_TRAIN8_group_resume_20261008 as group
import e2b_next_TRAIN8_episode_resume_20261008 as episode
import e2b_next_TRAIN8_collector_resume_20261008 as worker
import e2b_next_TRAIN8_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
read = lambda p: json.loads(Path(p).read_text())
ref = lambda p: {'path': str(Path(p).absolute()), 'sha256': group.sha(p)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    began = time.monotonic()
    group.require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45/empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.alarm(110)
    spec = read(group.PRESPEC)
    group.require(group.sha(group.PRESPEC) == group.PRESPEC_SHA, 'Root independent prespec changed')
    for path, digest in spec['sources'].items():
        group.require(group.sha(path) == digest, 'Root selector source changed')
    line = Path(spec['dataset_row']['path']).read_bytes().splitlines(keepends=True)[spec['dataset_row']['line_number']-1]
    group.require(__import__('hashlib').sha256(line).hexdigest() == spec['dataset_row']['raw_line_sha256'], 'Exact task row changed')
    task = json.loads(line)
    group.require(task['instance_id'] == group.TASK and task['repo'] == 'psf/requests' and task['base_commit'] == episode.BASE, 'Original task metadata changed')
    module_spec = importlib.util.spec_from_file_location('_TRAIN8_original_runner_CPU', ROOT/'benchmarks/run_one.py')
    runner = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(runner)
    group.require(group.sha(runner.__file__) == episode.prepared().RUNNER_SHA, 'Original runner changed')
    snapshot = ROOT/'data/snapshots/requests_7505.tgz'
    with tarfile.open(snapshot) as archive:
        members = archive.getmembers()
        expanded = sum(item.size for item in members)
        group.require(expanded <= 2**30 and all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members), 'Snapshot disk/path contract exceeded')
    checks = []
    def check(name, ok):
        group.require(ok, name); checks.append(name)
    def reject(name, fn):
        try: fn()
        except ValueError: checks.append(name); return
        raise ValueError('Missing rejection: ' + name)
    with tempfile.TemporaryDirectory(prefix='e2b-next-TRAIN8-reset-') as temporary:
        tmp = Path(temporary)
        runner_command = runner.command
        runner.command = lambda args, **kw: runner_command(args, **{**kw, 'timeout': min(kw.get('timeout') or 60, 60)})
        workspace = runner.start_workspace(episode.prepared().public_task(task), tmp/'original-reset')
        head = runner.command(['git', 'rev-parse', 'HEAD'], cwd=workspace)
        reset = episode.verify_snapshot_reset(task, {'snapshot_sha256': group.SNAPSHOT_SHA}, workspace, head, runner.command)
        check('actual_original_runner_snapshot_reset', group.sha(snapshot) == group.SNAPSHOT_SHA)
        disk = sum(p.stat().st_size for p in tmp.rglob('*') if p.is_file())
        check('actual_single_temp_disk_below_1GiB', disk <= 2**30)
        reject('wrong_original_task_rejected', lambda: episode.verify_snapshot_reset({**task, 'instance_id': 'fastapi_13786'}, {'snapshot_sha256': group.SNAPSHOT_SHA}, workspace, head, runner.command))
        reject('wrong_original_base_rejected', lambda: episode.verify_snapshot_reset({**task, 'base_commit': '0'*40}, {'snapshot_sha256': group.SNAPSHOT_SHA}, workspace, head, runner.command))
        reject('wrong_snapshot_rejected', lambda: episode.verify_snapshot_reset(task, {'snapshot_sha256': '0'*64}, workspace, head, runner.command))
        (workspace/'TRAIN8-untracked-CPU-fixture').write_text('Synthetic reset rejection fixture; never a training episode.\n')
        reject('dirty_fresh_reset_rejected', lambda: episode.verify_snapshot_reset(task, {'snapshot_sha256': group.SNAPSHOT_SHA}, workspace, head, runner.command))
        reset_file = group.RESET
        reset_evidence = {'schema': 'e2b_next_TRAIN8_snapshot_reset_CPU_evidence_v1', 'status': 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS',
            'task_number': 8, 'task_id': group.TASK, 'repo': task['repo'], 'dataset_row': spec['dataset_row'],
            'snapshot': ref(snapshot), 'reset': reset, 'primary_upstream': ref(episode.UPSTREAM),
            'primary_url': 'https://api.github.com/repos/psf/requests/git/commits/'+episode.BASE,
            'original_runner': ref(runner.__file__), 'expanded_archive_bytes': expanded, 'actual_temp_disk_bytes': disk,
            'temporary_folders': 1, 'temporary_removed_after_exit': True, 'GPU_Docker_framework_calls': 0}
        if reset_file.exists():
            group.require(read(reset_file) == reset_evidence, 'Retained actual snapshot reset differs')
        else:
            write(reset_file, reset_evidence)
        # Execute the original bootstrap/grader bodies with an explicit recording command fixture.
        # These fixtures test routing only, and never become task rewards or episode evidence.
        commands = []
        def recorded(args, **kw):
            commands.append(list(args))
            return subprocess.CompletedProcess(args, 0, 'CPU-fixture-container\n', '')
        runner.command = recorded
        runner.bootstrap('CPU-fixture-container', task['repo'], tmp/'bootstrap.log', created_at=task['created_at'])
        check('requests_bootstrap_explicit_dependencies', any('pytest-httpbin==2.1.0' in args and 'httpbin==0.10.4' in args and 'trustme' in args for args in commands))
        check('requests_bootstrap_no_fastapi_pin', not any('/sandbox/pin_fastapi.py' in args for args in commands))
        runner.start_workspace = lambda task, run_dir: workspace
        synthetic_task = {**task, 'test_patch': 'diff --git a/tests/test_requests.py b/tests/test_requests.py\n--- a/tests/test_requests.py\n+++ b/tests/test_requests.py\n@@ -0,0 +1 @@\n+pass\n'}
        (tmp/'verify-fixture').mkdir()
        runner.verify(synthetic_task, '', tmp/'verify-fixture')
        check('requests_grader_bridge_route', any(args[:2] == ['docker', 'run'] and '--network=bridge' in args and 'verify-'+str(os.getpid())+'-'+group.TASK in args for args in commands))
        check('original_pytest_grader_route', any('pytest' in args and 'tests/test_requests.py' in args and 'timeout=120' in args for args in commands))
        check('TRAIN8_no_environment_exclusions', group.TASK not in runner.ENVIRONMENT_EXCLUSIONS)
    oldfile = HERE/'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-preparation-v2.json'
    old = read(oldfile)
    sources = {}
    for path, digest in old['source_sha256'].items():
        group.require(group.sha(path) == digest, 'Qualified original source changed: '+path)
        sources[str(Path(path).absolute())] = digest
    files = [Path(__file__), Path(group.__file__), Path(episode.__file__), Path(worker.__file__), Path(reader.__file__),
        group.PRESPEC, group.RESET, episode.UPSTREAM, snapshot,
        HERE/'e2b-next-TRAIN8-upstream-fetch-receipt-resume-20261008-v1.json', oldfile, *map(Path, spec['sources']),
        HERE/'e2b-next-TRAIN8-CPU-preparation-failure-resume-20261008-v1.json',
        HERE/'e2b-next-TRAIN8-CPU-preparation-failure-resume-20261008-v2.json']
    sources.update({str(p.absolute()): group.sha(p) for p in files})
    packet = copy.deepcopy(old['packet'])
    packet.update(task_id=group.TASK, cycle_id='E2BTRAIN8_REQUESTS7505_OCT08_GROUP0', source_sha256=sources)
    packet['identity']['snapshot_sha256'] = group.SNAPSHOT_SHA
    group.task_gate(packet)
    check('collector_whole_source_inverse', len(worker.module_source()[1]) == 9)
    check('reader_whole_source_inverse', len(reader.module_source()[1]) == 5)
    runtime = worker.prepared().prepared()
    calls = []
    def collect(index, identity, cycle_id):
        calls.append(index)
        return {'attempt_index': index, 'seed': group.SEEDS[index], 'actor_identity': identity, 'cycle_id': cycle_id,
            'task_id': group.TASK, 'snapshot_sha256': group.SNAPSHOT_SHA, 'reset_observed': True, 'tool_attempt': True,
            'reward': 0., 'reward_source': 'grader:CPU-fixture-only', 'policy_checkpoint': identity['policy_checkpoint'],
            'policy_version': identity['policy_version'], 'policy_base': identity['base_model'], 'policy_precision': identity['precision'],
            'base_checkpoint_sha256': identity['base_checkpoint_sha256'], 'rollout_id': 'CPU-fixture-'+str(index),
            'environment_reset_id': 'CPU-fixture-reset-'+str(index), 'segments': [{'input_ids': [1, 2],
                'action_mask': [False, True], 'old_logprobs': [None, -1.], 'resum_segment_index': 0}],
            'density_calls': [{}], 'request_token_counts': [{'input_tokens': 1, 'output_tokens': 1}]}
    forbidden = lambda *a, **k: (_ for _ in ()).throw(ValueError('CPU fixture cannot invoke learner'))
    fixture = runtime.next_collectors(collect_attempt=collect, identity=packet['identity'], cycle_id=packet['cycle_id'], learn_export=forbidden, actor_reload=forbidden, fresh_learner_reload=forbidden)
    check('all_six_fresh_callbacks_once', calls == list(range(6)) and len(fixture['all6_new_reset_attempts']) == 6)
    check('original_uniform_skip_and_no_optimizer', fixture['population_reward_variance'] == 0 and fixture['original_zero_variance_skip_required'] is True and fixture['optimizer_steps'] is None)
    reject('old_task_record_rejected', lambda: group.geometry({**collect(0, packet['identity'], packet['cycle_id']), 'task_id': 'fastapi_13786'}, 0, packet['identity'], packet['cycle_id']))
    reject('wrong_prescribed_seed_rejected', lambda: group.geometry({**collect(0, packet['identity'], packet['cycle_id']), 'seed': 1}, 0, packet['identity'], packet['cycle_id']))
    reader.prepared()
    proof_file = HERE/'e2b-next-TRAIN8-CPU-proof-resume-20261008-v1.json'
    write(proof_file, {'schema': 'e2b_next_TRAIN8_targeted_CPU_regression_v1', 'status': 'PASS', 'checks': checks,
        'checks_passed': len(checks), 'worker_source_seams': worker.module_source()[1], 'reader_source_seams': reader.module_source()[1],
        'whole_original_source_inverse_exact': True, 'fixtures_are_synthetic_route_checks_only': True,
        'new_task_outcomes_read': False, 'actual_new_episodes_or_rewards': None, 'GPU_Docker_framework_calls': 0,
        'CPU': {'affinity': [45], 'wall_seconds': time.monotonic()-began, 'actual_VmHWM_bytes': int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024,
            'RLIMIT_AS_bytes': 2*2**30, 'external_seconds': 120, 'worker_seconds': 110},
        'snapshot_reset': ref(group.RESET), 'worker': ref(worker.__file__), 'reader': ref(reader.__file__)})
    sources[str(proof_file)] = group.sha(proof_file)
    packet['source_sha256'] = sources
    decision = 'Collect six fresh original SMALL TRAIN8 requests_7505 episodes under one initial-policy graph actor and the qualified projected summary input. Preserve actual q/action masks, original seeds/8steps/120s/512token/32k context/tool/grader, denominator6 and uniform skip; no optimizer.'
    prep = {'schema': 'e2b_next_TRAIN8_projected_summary_K6_preparation_v1', 'default_off': True, 'dispatch_admitted': False,
        'worker': str(Path(worker.__file__)), 'worker_sha256': group.sha(worker.__file__), 'prospective_reader': ref(reader.__file__),
        'source_sha256': sources, 'packet': packet, 'prespec': ref(group.PRESPEC), 'selected_task': {'task_number': 8, 'instance_id': group.TASK},
        'snapshot_reset_evidence': ref(group.RESET), 'CPU_source_proof': ref(proof_file), 'summary_input_protocol': worker.projection.CONTRACT,
        'planned_indices': list(range(6)), 'original_seeds': group.SEEDS, 'all6_new_actual_epoch_required': True,
        'no_prior_records_as_new_group': True, 'collector_only': True, 'optimizer_or_fullcycle_or_quality_admitted': False,
        'variance_assumption': False, 'initial_policy_unchanged': True, 'learner8192_guard_unchanged': True,
        'objective_or_sampling_arithmetic_changed': False, 'automatic_promotion': False,
        'previous_complete_original_group': spec['previous_complete_original_group'], 'resources': old['resources'],
        'decision': decision, 'hold_reason': 'Held for root source/archive/live-owner/resource review and admission. All six task8 episodes remain uncollected.',
        'worstcase_cost': 'Six hard120s episodes (720s), original parent1200/controller1290/queue1320 including actor startup and owned cleanup. GPU0/5CPU/64GiB/30000MiB added cap. The hard deadline can retain partial failure; no guaranteed variance or successful grade.'}
    worker.summary_protocol_gate(prep, packet)
    pfile = HERE/'e2b-next-TRAIN8-resume-20261008-preparation-v1.json'
    write(pfile, prep)
    manifest = read(HERE/'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-manifest-preparation-v2.json')
    manifest.update(label='e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v1', decision=decision, hold_reason=prep['hold_reason'],
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--plan', str(HERE/'e2b-next-TRAIN8-resume-20261008-admitted-plan-v1.json'), '--output', '{output}', '--run'],
        source_sha256={**sources, str(pfile): group.sha(pfile)})
    from gpu_queue import validate
    validate(manifest)
    mfile = HERE/'e2b-next-TRAIN8-resume-20261008-manifest-preparation-v1.json'
    write(mfile, manifest)
    cpu = read(HERE/'e2b-next-TRAIN-group-readout-resume-20261008-preparation-v2.json')
    for key in ('previous_failed_receipt', 'original_CPU_source_proof'):
        cpu.pop(key, None)
    cpu.update(reader=str(Path(reader.__file__)), reader_sha256=group.sha(reader.__file__), prespec=ref(group.PRESPEC),
        CPU_source_proof=ref(proof_file), source_sha256={**sources, str(pfile): group.sha(pfile)}, expected_job_label=manifest['label'],
        summary_input_protocol=worker.projection.CONTRACT, operation=None, default_off=True, dispatch_admitted=False,
        proposed_CPU_output=str(HERE/'e2b-next-TRAIN8-readout-resume-20261008-result-v1.json'),
        decision='Read actual task8 source/queue/native epoch/graph/8step/q/tool/grader/owned cleanup; require original base and upstream reset tree and complete projected summary coverage. Compute all6 variance only from actual binary grader rewards.',
        hold_reason=prep['hold_reason'])
    cfile = HERE/'e2b-next-TRAIN8-readout-resume-20261008-preparation-v1.json'
    write(cfile, cpu)
    signal.alarm(0)
    print(json.dumps({'status': 'FROZEN_HELD_TRAIN8', 'GPUpreparation': ref(pfile), 'manifest': ref(mfile),
        'CPUpreparation': ref(cfile), 'worker': ref(worker.__file__), 'reader': ref(reader.__file__), 'CPUproof': ref(proof_file),
        'snapshot_reset': ref(group.RESET), 'sourcepins': len(sources), 'checks_passed': len(checks), 'GPU_dispatches': 0}, indent=2))


if __name__ == '__main__':
    main()
