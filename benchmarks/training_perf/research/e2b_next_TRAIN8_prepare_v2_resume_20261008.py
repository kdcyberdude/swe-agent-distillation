"""CPU regression and held source-proven syntax guard; never dispatch/relabel old reward."""
import copy
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time

import e2b_next_TRAIN8_collector_v2_resume_20261008 as worker
import e2b_next_TRAIN8_readout_v2_resume_20261008 as reader
import e2b_next_TRAIN8_episode_v2_resume_20261008 as episode
import e2b_next_TRAIN8_syntax_grade_resume_20261008 as grade
from e2b_next_TRAIN8_group_resume_20261008 import require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v1'
read = lambda path: json.loads(Path(path).read_text())
ref = lambda path: {'path': str(Path(path).absolute()), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def main():
    require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45/empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.alarm(110)
    began = time.monotonic()
    oldfile = HERE/'e2b-next-TRAIN8-resume-20261008-preparation-v1.json'
    old = read(oldfile)
    baseline = grade.baseline_gate()
    checks = []
    def check(name, ok):
        require(ok, name); checks.append(name)
    def command(args, **kw):
        return subprocess.run(args, cwd=kw.get('cwd'), text=True, capture_output=True, timeout=30)
    attempt = JOB/'worker/cycle/attempt0'
    task = json.loads((ROOT/'data/tasks.jsonl').read_bytes().splitlines()[10])
    with tempfile.TemporaryDirectory(prefix='e2b-next-TRAIN8-syntax-guard-') as temporary:
        directory = Path(temporary)
        workspace = directory/'workspace'
        workspace.mkdir()
        extract = command(['tar', '-xzf', str(ROOT/'data/snapshots/requests_7505.tgz'), '-C', str(workspace)])
        require(extract.returncode == 0, 'CPU guard fixture snapshot extraction failed')
        (directory/'agent.patch').write_bytes((attempt/'agent.patch').read_bytes())
        (directory/'verification_pytest.log').write_bytes((attempt/'verification_pytest.log').read_bytes())
        applied = command(['git', 'apply', str(directory/'agent.patch')], cwd=workspace)
        require(applied.returncode == 0, 'Actual retained actor patch did not apply to CPU fixture')
        patch = (directory/'agent.patch').read_text()
        original_verification = {'resolved': False, 'pytest_exit_code': 4, 'failure_stage': 'pytest'}
        verification = copy.deepcopy(original_verification)
        check('observed_agent_patch_syntax_classifier_accepts', grade.classify(verification, task, patch, directory, command))
        check('original_binary_grader_decision_unchanged', verification['resolved'] is False and verification['pytest_exit_code'] == 4)
        check('unrelated_pytest2_not_classified', not grade.classify({**original_verification, 'pytest_exit_code': 2}, task, patch, directory, command))
        check('internal_pytest3_not_classified', not grade.classify({**original_verification, 'pytest_exit_code': 3}, task, patch, directory, command))
        check('nonpytest_stage_not_classified', not grade.classify({**original_verification, 'failure_stage': 'agent_patch_apply'}, task, patch, directory, command))
        check('resolved_true_not_changed', not grade.classify({**original_verification, 'resolved': True}, task, patch, directory, command))
        check('other_task_not_classified', not grade.classify(original_verification, {**task, 'instance_id': 'fastapi_13786'}, patch, directory, command))
        check('other_patch_file_not_classified', not grade.classify(original_verification, task, patch.replace('models.py', 'sessions.py'), directory, command))
        log = (directory/'verification_pytest.log').read_text()
        (directory/'verification_pytest.log').write_text(log.replace('SyntaxError:', 'RuntimeError:'))
        check('pytest4_without_matching_syntax_not_classified', not grade.classify(original_verification, task, patch, directory, command))
        (directory/'verification_pytest.log').write_text(log)
        link = verification['agent_source_syntax_classification']
        record = {'environment_reset_id': str(directory), 'task_id': 'requests_7505', 'direct_source_sha256': {link['path']: link['sha256']}}
        check('independent_reader_reparses_source_and_log', grade.qualified_grade(verification, record))
        check('missing_typed_witness_rejected', not grade.qualified_grade(original_verification, record))
        record['direct_source_sha256'] = {}
        try:
            grade.qualified_grade(verification, record)
        except ValueError:
            checks.append('unbound_witness_rejected')
        else:
            raise ValueError('Independent reader accepted unbound witness')
        witness = read(link['path'])
        check('single_temp_disk_below_1GiB', sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()) <= 2**30)
    check('worker_whole_v1_inverse', len(worker.module_source()[1]) == 2)
    check('reader_whole_v1_inverse', len(reader.module_source()[1]) == 2)
    episode.prepared(); reader.prepared(); worker.prepared().prepared()
    import e2b_offpolicy_cycle_readout_v1 as native_reader
    native_seam = reader.bind_grade_gate(native_reader)
    check('native_q_mask_density_grader_body_inverse', native_seam['whole_original_episode_inverse'])
    source_fields = copy.deepcopy(old['packet'])
    source_fields['agent_syntax_grade_contract'] = grade.CONTRACT
    proof_file = HERE/'e2b-next-TRAIN8-syntax-grade-CPU-proof-resume-20261008-v2.json'
    peak = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    require(peak <= 700*2**20, 'Actual CPU RSS exceeds allocation')
    write(proof_file, {'schema': 'e2b_next_TRAIN8_syntax_grade_targeted_CPU_regression_v2', 'status': 'PASS', 'checks': checks,
        'checks_passed': len(checks), 'worker_source_seams': worker.module_source()[1], 'reader_source_seams': reader.module_source()[1],
        'native_reader_seam': native_seam, 'classification_fixture': witness, 'fixture_only_no_training_episode': True,
        'old_actual_failure_and_all_tokens_retained': True, 'old_reward_relabelled': False, 'old_earned_episode': False,
        'CPU': {'affinity': [45], 'wall_seconds': time.monotonic()-began, 'actual_VmHWM_bytes': peak,
            'RLIMIT_AS_bytes': 2*2**30, 'actual_RSS_limit_bytes': 700*2**20, 'external_seconds': 120, 'worker_seconds': 110,
            'GPU_Docker_framework_calls': 0}})
    files = [Path(__file__), Path(worker.__file__), Path(reader.__file__), Path(episode.__file__), Path(grade.__file__),
        grade.BASELINE, grade.CLEANUP, proof_file, HERE/'e2b_next_TRAIN8_grader_cause_resume_20261008.py', oldfile,
        HERE/'e2b-next-TRAIN8-resume-20261008-admitted-plan-v1.json', HERE/'e2b-next-TRAIN8-resume-20261008-manifest-v1.json',
        HERE/'e2b-next-TRAIN8-resume-20261008-root-source-admission-v1.json']
    files.extend(JOB/name for name in ('job.json', 'launch.json', 'receipt.json'))
    files.extend(JOB/'worker'/name for name in ('executed-plan.json', 'prepared-packet.json', 'next-TRAIN-collector-controller.json'))
    files.extend(JOB/'worker/cycle'/name for name in ('full-cycle-parent.json', 'runtime-packet.json', 'collector0.log'))
    files.extend(path for path in attempt.iterdir() if path.is_file())
    sources = {}
    for path, digest in old['source_sha256'].items():
        require(sha(path) == digest, 'Frozen original source changed: '+path)
        sources[path] = digest
    sources.update({str(path): sha(path) for path in files})
    prep = copy.deepcopy(old)
    prep.update(schema='e2b_next_TRAIN8_source_syntax_K6_preparation_v2', default_off=True, dispatch_admitted=False,
        worker=str(Path(worker.__file__)), worker_sha256=sha(worker.__file__), prospective_reader=ref(reader.__file__),
        CPU_source_proof=ref(proof_file), source_sha256=sources, packet=source_fields,
        agent_syntax_grade_contract=grade.CONTRACT, original_binary_grader_unchanged=True,
        original_pytest_guard_refined_explicitly=True, prospective_only_no_old_reward_requalification=True,
        failed_original_operation={'job': str(JOB), 'receipt': ref(JOB/'receipt.json')},
        pristine_grader_baseline=ref(grade.BASELINE), baseline_cleanup=ref(grade.CLEANUP),
        decision='Prospective exact-source guard refinement: preserve original grader resolved=False when pytest4 is independently proven to arise from agent.patch models.py SyntaxError against a pristine qualified original baseline. Other pytest2/3/4 failures remain rejected. All acting q/masks, task, seeds and limits unchanged.',
        hold_reason='HELD. Old original attempt0 remains unearned and immutable. Root must review classification/objective preservation and decide qualification of retained attempt0 before any repeated seed or fresh GPU collection. This packet grants no recovery, reward relabel or automatic retry.')
    prep['packet']['source_sha256'] = sources
    worker.summary_protocol_gate(prep, prep['packet'])
    pfile = HERE/'e2b-next-TRAIN8-resume-20261008-preparation-v2.json'
    write(pfile, prep)
    manifest = read(HERE/'e2b-next-TRAIN8-resume-20261008-manifest-preparation-v1.json')
    manifest.update(label='e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v2', decision=prep['decision'], hold_reason=prep['hold_reason'],
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--plan', str(HERE/'e2b-next-TRAIN8-resume-20261008-admitted-plan-v2.json'), '--output', '{output}', '--run'],
        source_sha256={**sources, str(pfile): sha(pfile)})
    from gpu_queue import validate
    validate(manifest)
    mfile = HERE/'e2b-next-TRAIN8-resume-20261008-manifest-preparation-v2.json'
    write(mfile, manifest)
    cpu = read(HERE/'e2b-next-TRAIN8-readout-resume-20261008-preparation-v1.json')
    cpu.update(reader=str(Path(reader.__file__)), reader_sha256=sha(reader.__file__), CPU_source_proof=ref(proof_file),
        expected_job_label=manifest['label'], source_sha256={**sources, str(pfile): sha(pfile)}, operation=None,
        agent_syntax_grade_contract=grade.CONTRACT, decision=prep['decision'], hold_reason=prep['hold_reason'],
        proposed_CPU_output=str(HERE/'e2b-next-TRAIN8-readout-resume-20261008-result-v2.json'))
    cfile = HERE/'e2b-next-TRAIN8-readout-resume-20261008-preparation-v2.json'
    write(cfile, cpu)
    signal.alarm(0)
    print(json.dumps({'status': 'FROZEN_HELD_SYNTAX_GUARD_V2', 'GPUpreparation': ref(pfile), 'manifest': ref(mfile),
        'CPUpreparation': ref(cfile), 'CPUproof': ref(proof_file), 'worker': ref(worker.__file__), 'reader': ref(reader.__file__),
        'checks_passed': len(checks), 'sourcepins': len(sources), 'CPU': {'actual_VmHWM_bytes': peak}, 'GPU_dispatches': 0}, indent=2))


if __name__ == '__main__':
    main()
