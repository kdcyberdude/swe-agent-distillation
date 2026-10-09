"""Tiny source/routing/real-grader interface proof; no actor or GPU execution."""
import ast
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import resource
from types import SimpleNamespace
import sys
import tempfile
import time

import e2b_eight_step_collector_resume_20261008 as collector
import e2b_grpo_eight_step_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [36, 37]
    checks = []
    def check(name, condition):
        assert condition, name
        checks.append(name)
    def rejects(name, call):
        try:
            call()
        except (AssertionError, ValueError, KeyError, TimeoutError):
            checks.append(name)
            return
        raise AssertionError(name + ' accepted')
    check('stdlib_import_no_framework', not any(n in sys.modules for n in ('torch', 'numpy', 'pynvml')))
    original = collector.basis.load(collector.basis.EPISODE, '_eight_step_toy_source').module_source()
    changed = collector.episode_source(original)
    restored = changed.replace('seed=seed, max_steps=8,', 'seed=seed, max_steps=2,').replace(
        "'max_steps': 8, 'tool_seconds': 30", "'max_steps': 2, 'tool_seconds': 30")
    check('private_episode_inverse_entire_bytes_exact', restored == original)
    rejects('missing_original_step_seam_rejected', lambda: collector.episode_source(original.replace('max_steps=2', 'max_steps=3')))
    rejects('duplicate_original_step_seam_rejected', lambda: collector.episode_source(original + '\n# seed=seed, max_steps=2,\n'))
    before = inspect.getsource(collector.basis.collector_run)
    after = collector.collector_source()
    after = after.replace('episode_source(episode.module_source())', 'episode.module_source()').replace(
        'CONTEXT_SOURCE, EPISODE_SOURCE, STEP_BUDGET_SOURCE,', 'CONTEXT_SOURCE, EPISODE_SOURCE,').replace(
        "'STEP_BUDGET_SOURCE': STEP_BUDGET_SOURCE, ", '')
    check('collector_inverse_entire_bytes_exact', after == before)
    check('only_step_budget_literal_changes', len([n for n in ast.walk(ast.parse(changed))
        if isinstance(n, ast.keyword) and n.arg == 'max_steps' and isinstance(n.value, ast.Constant) and n.value.value == 8]) == 1)
    check('no_reward_or_sampler_source_change', "'reward': float(verification['resolved'])" in changed
        and 'max_output_tokens=512, temperature=1., top_p=1., seed=seed, max_steps=8,' in changed)
    function = next(n for n in ast.parse(changed).body if isinstance(n, ast.FunctionDef) and n.name == 'collect_attempt')
    with tempfile.TemporaryDirectory(prefix='e2b-eight-step-proof-') as directory:
        root = Path(directory); snapshot = root / 'data/snapshots/fastapi_14301.tgz'
        snapshot.parent.mkdir(parents=True); snapshot.write_bytes(b'SYNTHETIC SOURCE INTERFACE ONLY')
        runner_source = root / 'runner.py'; runner_source.write_text('# CPU fake, no model or task solution\n')
        identity = {'base_model': 'gemma-4-E2B-it', 'precision': 'bf16', 'actor_alias': 'nonzero-adapter',
            'snapshot_sha256': collector.sha(snapshot), 'policy_version': 'test', 'policy_checkpoint': 'c',
            'base_checkpoint_sha256': 'b'}
        calls, state = [], {}
        task = {'instance_id': 'fastapi_14301', 'base_commit': 'toy-commit'}
        def start_workspace(acting, run_dir):
            path = Path(run_dir) / 'workspace'; path.mkdir(); return path
        def run_mini(*args, **kwargs):
            check('actual_run_mini_eight_steps_and_original_limits_' + str(state['case']),
                kwargs['max_steps'] == 8 and kwargs['max_output_tokens'] == 512
                and kwargs['temperature'] == kwargs['top_p'] == 1. and kwargs['seed'] == 731731
                and kwargs['tool_timeout_seconds'] == 30 and kwargs['compaction_threshold'] == 16384)
            calls.append('run_mini')
            if state.get('timeout'):
                raise TimeoutError('Original parent collector120s hard deadline')
            return {'model_calls': state['count'], 'exit': {'exit_status': state['ending'], 'submission': ''}}
        def verify(acting, patch, run_dir):
            calls.append('verify'); state['patch'] = patch
            return {'resolved': state['resolved'], 'failure_stage': None if state['resolved'] else 'pytest',
                    'pytest_exit_code': 0 if state['resolved'] else 1}
        fake = SimpleNamespace(load_task=lambda _: task, start_workspace=start_workspace,
            command=lambda *a, **k: SimpleNamespace(returncode=0, stdout='toy-commit'), run_mini=run_mini,
            collect_patch=lambda _: 'real partial patch from fake source interface', verify=verify, GRADER_VERSION='toy')
        @contextmanager
        def capture(run_dir):
            count = state['count']; records = [dict(training_eligible=True, request_kind='agent', policy_base='gemma-4-E2B-it',
                policy_precision='bf16', policy_version='test', checkpoint_id='c', served_model='nonzero-adapter',
                rollout_id='toy-attempt0', prompt_token_ids=[1], completion_token_ids=[2], selected_logprobs=[-.5],
                segment_index=0) for _ in range(count)]
            (run_dir / 'training_calls.jsonl').write_text('\n'.join(json.dumps(x) for x in records))
            (run_dir / 'density-calls.json').write_text(json.dumps([{'direct_source_sha256': {}} for _ in range(count)]))
            (run_dir / 'trajectory.json').write_text(json.dumps({'messages': [
                {'role': 'assistant', 'extra': {'actions': [{'command': 'toy original tool'}]}}, {'role': 'tool'}]}))
            yield
        namespace = {'ROOT': root, 'RUNNER': runner_source, 'RUNNER_SHA': collector.sha(runner_source),
            'MODEL': 'gemma-4-E2B-it', 'PARTITION': runner_source, 'UPSTREAM_EVIDENCE': runner_source,
            'ORIGINAL_EPISODE': HERE / 'e2b_public_episode_v1.py', '__file__': str(Path(__file__).resolve()),
            'verify_snapshot_reset': lambda *a: {'base_commit': 'toy-commit'},
            'public_task': lambda t: t, 'require': collector.require, 'sha': collector.sha,
            'segments_from_calls': collector.basis.load(HERE / 'e2b_public_episode_v1.py', '_eight_step_segments').segments_from_calls,
            'urlsplit': __import__('urllib.parse', fromlist=['urlsplit']).urlsplit,
            'Path': Path, 'sys': SimpleNamespace(path=[]), 'time': time, 'json': json,
            'importlib': SimpleNamespace(util=SimpleNamespace(spec_from_file_location=lambda *a:
                SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None)), module_from_spec=lambda _: fake)),
            'environment': lambda: __import__('contextlib').nullcontext()}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<original-eight-step-collect>', 'exec'), namespace)
        for index, (count, ending, resolved) in enumerate([(8, 'LimitsExceeded', False), (3, 'Submitted', True)]):
            state.update(case=index, count=count, ending=ending, resolved=resolved, timeout=False)
            record = namespace['collect_attempt'](task_id='fastapi_14301', attempt_index=0, identity=identity,
                cycle_id='toy', seed=731731, run_dir=root / ('case' + str(index)), endpoint='http://127.0.0.1:18080/v1',
                capture_context=capture, actor_gate=lambda i: i == identity)
            check('original_partial_patch_and_binary_grader_' + str(index), record['reward'] == float(resolved)
                and state['patch'] == 'real partial patch from fake source interface' and record['episode']['model_calls'] == count
                and record['diagnostic_limits'] == {'max_steps': 8, 'max_output_tokens': 512, 'tool_seconds': 30})
        state.update(case=2, count=8, timeout=True); calls.clear()
        rejects('hard_timeout_produces_no_graded_episode', lambda: namespace['collect_attempt'](task_id='fastapi_14301',
            attempt_index=0, identity=identity, cycle_id='toy', seed=731731, run_dir=root / 'timeout',
            endpoint='http://127.0.0.1:18080/v1', capture_context=capture, actor_gate=lambda _: True))
        check('no_timeout_reward_or_episode_file', 'verify' not in calls and not (root / 'timeout/e2b-episode.json').exists())
    packet = {'rollout_budget': collector.BUDGET, 'source_sha256': {str(reader.STEP_COLLECTOR): 'a' * 64}}
    record = {'attempt_index': 0, 'diagnostic_limits': {'max_steps': 8, 'max_output_tokens': 512, 'tool_seconds': 30},
        'episode': {'model_calls': 8, 'exit': {'exit_status': 'LimitsExceeded', 'submission': ''}},
        'segments': [{}] * 8, 'density_calls': [{}] * 8, 'complete_episode_seconds': 90.,
        'direct_source_sha256': {str(reader.STEP_COLLECTOR): 'a' * 64}}
    check('independent_reader_closed_stepcap_admission', reader.step_budget(record, packet)['model_calls'] == 8)
    for name, change in [('wrong_maxsteps', {'diagnostic_limits': {'max_steps': 2, 'max_output_tokens': 512, 'tool_seconds': 30}}),
        ('over_eight_calls', {'episode': {'model_calls': 9, 'exit': record['episode']['exit']}}),
        ('missing_calls', {'density_calls': [{}] * 7}),
        ('false_early_stepclosure', {'episode': {'model_calls': 7, 'exit': record['episode']['exit']}}),
        ('hard_timeout_fabricated_closure', {'episode': {'model_calls': 8, 'exit': {'exit_status': 'TimeoutError', 'submission': ''}}}),
        ('over_attempt_cap', {'complete_episode_seconds': 120.001}),
        ('unbound_collector', {'direct_source_sha256': {str(reader.STEP_COLLECTOR): 'b' * 64}})]:
        rejects(name, lambda change=change: reader.step_budget({**record, **change}, packet))
    old_tree = ast.parse((HERE / 'e2b_grpo_reboot_committed_readout_resume_20261008.py').read_text())
    new_tree = ast.parse(Path(reader.__file__).read_text())
    for name in ('committed', 'committed_packet', 'read', 'pin', 'roles', 'main'):
        old = next(n for n in old_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        new = next(n for n in new_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        check('original_reader_' + name + '_AST_exact', ast.dump(old) == ast.dump(new))
    entry = (HERE / 'e2b_offpolicy_parent_eight_step_resume_20261008.py').read_text()
    check('self_entry_and_private_callback_dispatch', "runtime.main.__globals__['_offpolicy_collect'] = collector_run" in entry
        and "'__file__': str(Path(__file__).resolve())" in entry)
    check('original120s_attempt_and1200parent_guards_preserved', 'self.wait(process, 120' in
        (HERE / 'e2b_full_cycle_parent_v1.py').read_text() and collector.BUDGET['parent_timeout_seconds'] == 1200)
    elapsed = time.monotonic() - began
    check('bounded_CPU_no_actual_model_or_arrays', elapsed < 120 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 2 * 2**30
        and not any(n in sys.modules for n in ('torch', 'numpy', 'pynvml')))
    paths = (Path(__file__).resolve(), HERE / 'e2b_eight_step_collector_resume_20261008.py',
             HERE / 'e2b_offpolicy_parent_eight_step_resume_20261008.py', Path(reader.__file__).resolve())
    result = {'schema': 'e2b_eight_step_original_task_CPU_source_interface_proof_v1', 'status': 'PASS',
        'checks': checks, 'check_count': len(checks), 'source_sha256': {str(p): collector.sha(p) for p in paths},
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': elapsed,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'GPU_calls': 0, 'framework_imports': 0,
        'actual_new_episode_or_reward_errors_read': False, 'real_nonzero_variance_or_update_qualified': False,
        'scope': 'Tiny fake runner tests original binary-grader interfaces and both step-closed/early-submitted episodes; timeout cannot create episode/reward. Entire private collector inverse source is exact. Synthetic rewards are proof fixtures only, never training data. Original actual sampler/objective/Adam/RNG/lifecycle CPU proofs reused, not repeated.'}
    output = HERE / 'e2b-grpo-eight-step-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({'status': result['status'], 'checks': len(checks), 'sha256': collector.sha(output), 'wall_seconds': elapsed}))


if __name__ == '__main__':
    main()
