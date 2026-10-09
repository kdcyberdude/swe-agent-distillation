"""Focused typed-prefix and collector-only dispatch proof; no GPU/framework."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2b_graph_cycle_resume_collector_resume_20261008 as entry
import e2b_graph_cycle_resume_epoch_group_resume_20261008 as group


def run():
    began = time.monotonic()
    assert len(os.sched_getaffinity(0)) == 1
    prefix = group.validate_prefix(json.loads(entry.PREFIX.read_text()))
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append({'name': name, 'passed': True})

    def rejects(name, callback):
        try:
            callback()
        except (ValueError, KeyError):
            check(name, True)
        else:
            check(name, False)

    for name, mutate in [('duplicate index', lambda p: p['records'][1].update(attempt_index=0)),
                         ('wrong seed', lambda p: p['records'][0].update(seed=731734)),
                         ('unknown epoch', lambda p: p['records'][0].update(epoch_id='foreign')),
                         ('rebound actor', lambda p: p['records'][0]['actor_identity'].update(actor_worker_pid=999)),
                         ('changed initial adapter', lambda p: p['common_policy'].update(adapter_sha256='bad')),
                         ('promoted incomplete group', lambda p: p.update(all_six_records_complete=True)),
                         ('learner cap fabricated', lambda p: p.update(learner_ceiling_admitted=True)),
                         ('fake CPU authority', lambda p: p['authority'].update(sha256='0'*64))]:
        bad = copy.deepcopy(prefix)
        mutate(bad)
        rejects(name, lambda: group.validate_prefix(bad))
    import e2b_offpolicy_learner_v1 as learner
    previous_core = learner.core
    try:
        runtime = entry.prepared()
        actual_core = runtime.Parent.run.__globals__['learner'].core
        # A tiny fake real-record interface exercises route/cardinality, not density math.
        identity = copy.deepcopy(prefix['epochs'][0]['actor_identity'])
        identity['actor_worker_pid'] += 1
        called = []

        def collect(index, actual_identity, cycle_id):
            called.append(index)
            return {'attempt_index': index, 'seed': group.SEEDS[index], 'actor_identity': actual_identity,
                    'cycle_id': cycle_id, 'task_id': 'fastapi_14301', 'snapshot_sha256': actual_identity['snapshot_sha256'],
                    'policy_version': actual_identity['policy_version'], 'policy_checkpoint': actual_identity['policy_checkpoint'],
                    'policy_base': actual_identity['base_model'], 'policy_precision': actual_identity['precision'],
                    'base_checkpoint_sha256': actual_identity['base_checkpoint_sha256'],
                    'reset_observed': True, 'tool_attempt': True, 'reward': 0., 'reward_source': 'grader:CPU-fake',
                    'rollout_id': 'fake-'+str(index), 'environment_reset_id': 'fake-reset-'+str(index),
                    'segments': [{'input_ids': [1, 2], 'action_mask': [False, True],
                                  'old_logprobs': [None, -.1], 'resum_segment_index': 0}],
                    'density_calls': [{}], 'request_token_counts': [{'input_tokens': 1, 'output_tokens': 1}]}

        def forbidden(*args, **kwargs):
            raise AssertionError('Forbidden learner/reload callback called')

        result = runtime.resume_collectors(collect_attempt=collect, identity=identity,
            cycle_id=prefix['logical_cycle_id'], learn_export=forbidden,
            actor_reload=forbidden, fresh_learner_reload=forbidden)
        check('only pending3..5 are collected once', called == [3, 4, 5])
        check('collector-only result does not claim optimizer orK6', result['new_tool_attempts'] == 3
              and result['optimizer_steps'] is None and result['full_K6_or_update_qualified'] is False)
        old_identity = prefix['epochs'][0]['actor_identity']
        rejects('archived PID cannot become fresh epoch', lambda: runtime.resume_collectors(
            collect_attempt=collect, identity=old_identity, cycle_id=prefix['logical_cycle_id'],
            learn_export=forbidden, actor_reload=forbidden, fresh_learner_reload=forbidden))
        for method in ('learn', 'learner_phase', '_learner_phase', 'reload_actor', '_reload_actor'):
            rejects('runtime trap '+method, lambda m=method: getattr(runtime.Parent, m)(None))
        run_constants = runtime.Parent.run.__code__.co_consts
        check('original cleanup/return success becomes collector-only', 'collector_only_pass' in run_constants
              and 'full_cycle_pass' not in run_constants)
        check('runtime entry is actual new collector source', runtime.main.__globals__['__file__'] == str(Path(entry.__file__).resolve()))
        from e2b_offpolicy_parent_v1 import lifecycle_source
        import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
        code = resources.extract(lifecycle_source(), '_collect', 'Parent')
        code = code.replace('str(PYTHON)', 'str(COLLECTOR_PYTHON)').replace('[12, 13]', "self.packet['collector_cores']")
        before = "learner.preflight(self.packet, {'actor_identity': identity, 'cycle_id': cycle_id, 'rollouts': [record]})"
        after = '_resume_geometry(record, index, identity, cycle_id)'
        check('post-collection seam is unique and AST inverse exact', code.count(before) == 1
              and ast.dump(ast.parse(code)) == ast.dump(ast.parse(code.replace(before, after).replace(after, before))))
        check('original learner preflight still8192', "packet['learner_sequence_max']==8192" in (HERE/'e2b_offpolicy_admission_v1.py').read_text())
    finally:
        learner.core = previous_core
    proc = subprocess.run([sys.executable, str(Path(entry.__file__).resolve())], capture_output=True, text=True, check=True, timeout=5)
    check('default-off performs zero service/framework/GPU calls', json.loads(proc.stdout) == {
        'status': 'default_off', 'framework_imports': 0, 'GPU_calls': 0, 'services_started': 0})
    check('proof imported no model/framework', not any(n in sys.modules for n in ('torch', 'numpy', 'transformers', 'triton')))
    return {'schema': 'e2b_graph_pending_collectors_CPU_source_proof_v1', 'status': 'PASS',
            'entry_sha256': group.sha(entry.__file__), 'binder_sha256': group.sha(group.__file__),
            'proof_source_sha256': group.sha(__file__), 'earned_prefix_sha256': group.sha(entry.PREFIX),
            'checks': checks, 'checks_count': len(checks), 'GPU_HTTP_model_framework_calls': 0,
            'actual_future_records_or_rewards_assessed': False, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
            'wall_seconds': time.monotonic() - began,
            'maximum_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
