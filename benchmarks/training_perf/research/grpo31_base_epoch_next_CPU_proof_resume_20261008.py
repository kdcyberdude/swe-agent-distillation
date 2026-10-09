"""Next original index routing/prefix negatives; no rollout/native payloads."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo31_base_epoch_next_supervisor_resume_20261008 as supervisor
import grpo31_base_epoch_next_episode_resume_20261008 as episode


def main():
    began = time.monotonic(); checks = []
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2 ** 30, 2 * 2 ** 30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Next source proof120s')))
    signal.alarm(120)

    def check(name, value):
        if not value:
            raise AssertionError(name)
        checks.append(name)

    def rejects(name, call):
        try:
            call()
        except (ValueError, KeyError, TypeError):
            checks.append(name)
        else:
            raise AssertionError(name + ' accepted')

    inverse = copy.deepcopy(episode._tree)
    found = 0
    for node in ast.walk(inverse):
        if isinstance(node, ast.BoolOp) and ast.unparse(node) == "args.index == manifest['bounded_attempt_index'] and args.index in (2, 3, 4, 5)":
            original = ast.parse("args.index == manifest['bounded_attempt_index'] == 1", mode='eval').body
            node.__class__ = ast.Compare; node.__dict__.clear(); node.__dict__.update(original.__dict__); found += 1
    check('exact single generic index guard inverse', found == 1 and ast.dump(inverse, include_attributes=False)
          == ast.dump(episode.prior._tree, include_attributes=False))
    check('original six-row build code unchanged', episode.build_original.__code__.co_code == episode.prior.build_original.__code__.co_code)
    check('canonical validation repair helper identity unchanged', episode.fixed_group_namespace is episode.prior.fixed_group_namespace
          and episode.repaired_validator_tree is episode.prior.repaired_validator_tree)
    for index in range(2, 6):
        tree, seams, replacements = supervisor.tree(index)
        inverse = copy.deepcopy(tree)
        reverse = {value: key for key, value in replacements.items()}
        for node in ast.walk(inverse):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse:
                node.value = reverse[node.value]
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in reverse: alias.name = reverse[alias.name]
            if isinstance(node, ast.keyword) and node.arg == 'bounded_attempt_index': node.value.value = 1
            if isinstance(node, ast.List):
                for i in range(len(node.elts) - 1):
                    if isinstance(node.elts[i], ast.Constant) and node.elts[i].value == '--index' and isinstance(node.elts[i+1], ast.Constant) and node.elts[i+1].value == str(index):
                        node.elts[i+1].value = '1'
            if isinstance(node, ast.Subscript) and ast.unparse(node) == "episode_manifest['episodes'][" + str(index) + ']': node.slice.value = 1
        check('exact original supervisor route inverse ' + str(index), ast.dump(inverse, include_attributes=False)
              == ast.dump(supervisor.prior._tree, include_attributes=False) and all(n == 1 for n in seams.values()))
        runtime = supervisor.prepared(index)
        check('bound native prepared route/limits ' + str(index), runtime['PREPARATION'].name == supervisor.names(index) + '-preparation-v1.json'
              and runtime['GLOBAL_DEADLINE'] == 3500 and runtime['SERVICE_LIFETIME'] == 3300 and runtime['HARD_STOP'] == 30)
    for index in (-1, 0, 1, 6, True, '2'):
        rejects('unsupported attempt ' + repr(index), lambda i=index: supervisor.prepared(i))
    # Reuse synthetic fixtures only, rather than archived action/native arrays.
    import grpo31_archived_case_export_CPU_proof_resume_20261008 as toy
    import grpo31_base_epoch_group_v2_resume_20261008 as binder
    toy.EXPORT = __import__('grpo31_archived_case_export_resume_20261008')
    toy.GROUP = binder
    exports = [toy.fixture(i, i % 2)[3] for i in range(5)]
    source = HERE.parents[2] / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'
    old_read, old_sha = supervisor.prior.d.read, supervisor.prior.d.sha
    try:
        for index in range(2, 6):
            spec = {'maximum_completed_attempts': index, 'policy': exports[0]['policy'], 'instance_id': 'toy-task',
                    'base_checkpoint_sha256': '1' * 64, 'original_records_source': {'path': str(source), 'sha256': old_sha(source)}}
            group = binder.assemble(exports[:index], spec)
            plan = {'bounded_attempt_index': index, 'prior_partial_group': {'path': 'prefix', 'sha256': 'a' * 64,
                    'source_admission': {'path': 'root', 'sha256': 'a' * 64}}, 'seeds': binder.SEEDS, 'task': {'instance_id': 'toy-task'}}
            supervisor.prior.d.read = lambda _: group
            supervisor.prior.d.sha = lambda _: 'a' * 64
            handoff = supervisor.partial_gate(plan)
            check('exact prefix/latest seed distinct epochs ' + str(index), handoff['prescribed_attempt_index'] == index
                  and handoff['prescribed_seed'] == binder.SEEDS[index] and handoff['planned_denominator'] == 6
                  and handoff['optimizer_admission'] is False and handoff['previous_completed_attempts'] == index)
            for name, change in (
                ('wrong count', lambda g: g.update(completed_attempts=1)),
                ('fake pending denominator', lambda g: g.update(pending_attempts=0)),
                ('fake common epoch', lambda g: g.update(no_fake_common_epoch=False)),
                ('duplicate prior episode', lambda g: g['episodes'].__setitem__(1, g['episodes'][0])),
                ('missing prior epoch', lambda g: g['per_attempt_epochs'].pop()),
                ('same epoch relabeled', lambda g: g['per_attempt_epochs'][1].update(binding=g['per_attempt_epochs'][0]['binding'])),
                ('out of order epoch', lambda g: g['per_attempt_epochs'][1].update(attempt_index=0)),
                ('prior optimizer claimed', lambda g: g.update(optimizer_admission=True)),
                ('fake records/fullK6', lambda g: g.update(records=[])),
            ):
                bad = copy.deepcopy(group); change(bad); supervisor.prior.d.read = lambda _, g=bad: g
                rejects(name + ' before index ' + str(index), lambda p=plan: supervisor.partial_gate(p))
            supervisor.prior.d.read = lambda _: group
            supervisor.prior.d.sha = lambda _: 'b' * 64
            rejects('changed latest binder hash ' + str(index), lambda p=plan: supervisor.partial_gate(p))
            supervisor.prior.d.sha = old_sha
        rejects('null pending prefix never admitted', lambda: supervisor.partial_gate({'bounded_attempt_index': 2, 'prior_partial_group': None}))
    finally:
        supervisor.prior.d.read, supervisor.prior.d.sha = old_read, old_sha
    check('source helpers restored', supervisor.prior.d.read is old_read and supervisor.prior.d.sha is old_sha)
    import grpo31_base_epoch_next_readout_resume_20261008 as reader
    for index in range(2, 6):
        tree, seams, replacements = reader.tree(index)
        inverse = copy.deepcopy(tree); reverse = {v: k for k, v in replacements.items()}
        for node in ast.walk(inverse):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse:
                node.value = reverse[node.value]
            if isinstance(node, ast.Compare) and ast.unparse(node) == "manifest['bounded_attempt_index'] == " + str(index): node.comparators[0].value = 1
            if isinstance(node, ast.Compare) and ast.unparse(node) == "actual['rollout_index'] == " + str(index): node.comparators[0].value = 1
            if isinstance(node, ast.Subscript) and ast.unparse(node) in ("manifest['episodes'][" + str(index) + ']', "plan['seeds'][" + str(index) + ']'): node.slice.value = 1
        check('strict native reader full inverse AST ' + str(index), ast.dump(inverse, include_attributes=False)
              == ast.dump(reader.prior._tree, include_attributes=False))
        code, changes = reader.export_source(index)
        for before, after in reversed(changes):
            check('unique export source inverse ' + str(index) + ':' + before[:28], code.count(after) == 1)
            code = code.replace(after, before)
        check('full case/CURRENT exporter inverse bytes ' + str(index), code == inspect.getsource(reader.prior.assess_export))
        namespace = reader.prepared(index)
        check('exact inherited CPU admission bytecode ' + str(index), namespace['admission'].__code__.co_code
              == reader.prior.admission.__code__.co_code
              and namespace['ADMITTED'].name == supervisor.names(index) + '-readout-admitted-plan-v2.json')
    for module in (supervisor, episode, reader):
        output = subprocess.check_output([sys.executable, str(Path(module.__file__).resolve())], text=True)
        check('actual default off ' + Path(module.__file__).name, json.loads(output)['GPU_calls'] == 0)
    check('no frameworks/rollout/services', not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    result = {'schema': 'grpo31_original_next_BASE_prefix_source_proof_v1', 'status': 'PASS', 'checks': checks,
              'check_count': len(checks), 'source_sha256': {str(Path(p).resolve()): old_sha(p) for p in (__file__, supervisor.__file__, episode.__file__, reader.__file__)},
              'original_seed1_proofs_reused': True, 'original_run_attempt_or_math_changes': False,
              'future_rollout_native_payloads_read': False, 'GPU_HTTP_framework_service_calls': 0,
              'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
                                'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
