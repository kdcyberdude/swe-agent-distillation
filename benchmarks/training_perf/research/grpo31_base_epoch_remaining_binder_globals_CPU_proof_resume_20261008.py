"""Actual execute/capacity prefixes and all nested global names; no live work."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo31_base_epoch_next_supervisor_v3_resume_20261008 as supervisor
import grpo31_base_epoch_next_readout_v4_resume_20261008 as reader
import grpo31_base_epoch_remaining_binder_CLI_CPU_proof_resume_20261008 as previous
import grpo31_archived_case_export_CPU_proof_resume_20261008 as fixture
import grpo31_base_epoch_group_v2_resume_20261008 as binder
fixture.EXPORT = __import__('grpo31_archived_case_export_resume_20261008'); fixture.GROUP = binder


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    began = time.monotonic(); checks = []; audits = []
    os.sched_setaffinity(0, {46}); resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Complete namespace110s'))); signal.alarm(110)

    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)

    # Reuse the exact qualified CLI/archive/admission proof body with only its
    # expected predecessor/successor worker filename literals advanced once.
    old_source = Path(previous.__file__).resolve()
    if sha(old_source) != '67a4d33c9d4fb6f5080667dbf7a5863d49c93866a758dc5f75a2a0a4d7954a7c':
        raise ValueError('Frozen prior CLI proof changed')
    node = next(node for node in ast.parse(old_source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    original = copy.deepcopy(node)
    substitutions = {'grpo31_base_epoch_next_supervisor_resume_20261008.py': 'grpo31_base_epoch_next_supervisor_v2_resume_20261008.py',
        'grpo31_base_epoch_next_supervisor_v2_resume_20261008.py': 'grpo31_base_epoch_next_supervisor_v3_resume_20261008.py'}
    counts = {key: 0 for key in substitutions}
    for item in ast.walk(node):
        if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value in substitutions:
            counts[item.value] += 1; item.value = substitutions[item.value]
    check('exact two expected-worker literals in prior full proof', set(counts.values()) == {1})
    inverse = copy.deepcopy(node); reverse = {v: k for k, v in substitutions.items()}
    for item in ast.walk(inverse):
        if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value in reverse: item.value = reverse[item.value]
    check('prior full CLI/archive proof inverse AST exact', ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False))
    namespace = {**vars(previous), 'supervisor': supervisor, 'reader': reader, '__file__': __file__}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), __file__ + ':reused original CLI proof', 'exec'), namespace)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured): namespace['main']()
    prior_result = json.loads(captured.getvalue())
    check('all94 original CLI/archive/admission and episode checks on new routes', prior_result['status'] == 'PASS' and prior_result['check_count'] == 94)
    exports = [fixture.fixture(index, index % 2)[3] for index in range(5)]
    class ReachedPrefix(Exception): pass
    for index in range(2, 6):
        runtime = supervisor.prepared(index); older = supervisor.prior.prepared(index)
        check(f'{index}: exact qualified resource module object restored', runtime['resource'] is supervisor.resource
            and supervisor.resource is supervisor.prior.prior.prior.resource and callable(runtime['resource'].setrlimit))
        for label, scope in (('worker', runtime), ('service', vars(runtime['service'])), ('authority', vars(runtime['d']))):
            audit = supervisor.unresolved_globals(scope); audits.append(dict(index=index, scope=label, **audit))
            check(f'{index}: all own and nested {label} code globals resolved', not audit['missing'])
        check(f'{index}: original execute code/constants/defaults/closure exact', all(
            getattr(runtime['execute'].__code__, key) == getattr(older['execute'].__code__, key)
            for key in ('co_code', 'co_consts', 'co_freevars', 'co_cellvars'))
            and runtime['execute'].__defaults__ == older['execute'].__defaults__
            and runtime['execute'].__kwdefaults__ == older['execute'].__kwdefaults__
            and runtime['execute'].__closure__ == older['execute'].__closure__)
        source_tree, seams, changes = supervisor.tree(index); inverse = copy.deepcopy(source_tree)
        reverse = {v: k for k, v in changes.items()}
        for item in ast.walk(inverse):
            if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value in reverse: item.value = reverse[item.value]
        check(f'{index}: metadata-only tree inverse exact', set(seams.values()) == {1}
            and ast.dump(inverse, include_attributes=False) == ast.dump(supervisor.prior.tree(index)[0], include_attributes=False))
        spec = dict(maximum_completed_attempts=index, policy=exports[0]['policy'], instance_id='toy-task', base_checkpoint_sha256='1'*64,
            original_records_source=dict(path=str(HERE.parents[2] / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py')))
        partial = binder.assemble(exports[:index], spec)
        plan = dict(bounded_attempt_index=index, seeds=binder.SEEDS, task={'instance_id': 'toy-task'},
            prior_partial_group=dict(path=str(HERE / 'synthetic-admitted-prefix.json'), sha256='a'*64,
                source_admission=dict(path=str(HERE / 'synthetic-prefix-root.json'), sha256='a'*64)))
        events = []; actual_limit = resource.getrlimit(resource.RLIMIT_AS)
        authority = runtime['d']; old_read, old_sha, old_write = authority.read, authority.sha, authority.write
        old_prepared, old_argv = supervisor.prepared, sys.argv
        class PassiveOutput:
            def mkdir(self, *, mode): events.append(('mkdir', mode))
            def __truediv__(self, name): return HERE / 'synthetic-passive-output' / name
        output = PassiveOutput()
        try:
            authority.read = lambda _: partial; authority.sha = lambda _: 'a'*64
            def wrote(path, value):
                events.append(('partial_gate_write', str(path), value)); raise ReachedPrefix()
            authority.write = wrote
            runtime['resource'] = SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,
                setrlimit=lambda kind, values: events.append(('setrlimit', kind, values)))
            runtime['support'] = lambda: events.append(('support',)) or (SimpleNamespace(), None)
            runtime['queue_admission'] = lambda actual_output, actual_plan: events.append(('queue_admission', actual_output, actual_plan)) or (plan, {'synthetic': True})
            # Actual argparse and actual execute code run; only external
            # boundaries are passive. The real original partial gate executes.
            with tempfile.TemporaryDirectory(prefix='grpo31-execute-prefix-source-') as directory:
                parsed = Path(directory) / 'plan.json'; parsed.write_text(json.dumps({'bounded_attempt_index': index}))
                runtime_execute = runtime['execute']
                runtime['execute'] = lambda ignored_output, actual_plan: runtime_execute(output, actual_plan)
                supervisor.prepared = lambda actual_index, wanted=index: runtime if actual_index == wanted else (_ for _ in ()).throw(ValueError('Wrong CLI index'))
                sys.argv = [supervisor.__file__, '--run', '--plan', str(parsed), '--output', str(Path(directory) / 'unused-output')]
                try: supervisor.main()
                except ReachedPrefix: pass
                else: raise AssertionError('Actual execute prefix did not reach partial gate')
            check(f'{index}: actual execute resource/support/output/queue/partial order', [event[0] for event in events]
                == ['setrlimit', 'support', 'mkdir', 'queue_admission', 'partial_gate_write'])
            check(f'{index}: actual original4GiB RLIMIT request exercised passively', events[0] == ('setrlimit', resource.RLIMIT_AS, (4*2**30, 4*2**30)))
            check(f'{index}: real typed prefix gate ran with exact prior count/seed', events[-1][2]['prescribed_attempt_index'] == index
                and events[-1][2]['previous_completed_attempts'] == index and events[-1][2]['prescribed_seed'] == binder.SEEDS[index])
        finally:
            authority.read, authority.sha, authority.write = old_read, old_sha, old_write
            supervisor.prepared, sys.argv = old_prepared, old_argv
        check(f'{index}: no real process limit change and original dependencies restored', resource.getrlimit(resource.RLIMIT_AS) == actual_limit
            and authority.read is old_read and authority.sha is old_sha and authority.write is old_write)
    # Exercise the actual capacity request prefix through its original 32760P
    # +8T body; stop at the first evidence write, before file/HTTP operations.
    service = supervisor.prepared(2)['service']; scope = service.request.__globals__
    saved = {name: scope[name] for name in ('d', 'owned', 'Path')}; old_path = sys.path[:]; capacity_events = []
    class PassivePath:
        def __init__(self, value): self.path = value.path if isinstance(value, PassivePath) else Path(value)
        @property
        def parent(self): return PassivePath(self.path.parent)
        def is_relative_to(self, other): return self.path.is_relative_to(PassivePath(other).path)
        def exists(self): return False
        def mkdir(self, *, mode): capacity_events.append(('mkdir', mode))
        def __truediv__(self, name): return PassivePath(self.path / name)
        def __str__(self): return str(self.path)
    def write_capacity(path, body):
        capacity_events.append(('request_body', str(path), body)); raise ReachedPrefix()
    try:
        scope['d'] = SimpleNamespace(preflight=lambda path: capacity_events.append(('preflight', str(path)))
            or dict(diagnostic_role='actor', resource_request={'ports': [8081]}),
            require=binder.require, ADAPTERS=HERE.parents[2] / 'grpo_workstation_lab/adapters', write=write_capacity)
        scope['owned'] = lambda path: capacity_events.append(('owned', str(path))) or {'synthetic_owner': True}
        scope['Path'] = PassivePath
        try: service.request(HERE / 'synthetic-capacity/manifest.json', HERE / 'synthetic-capacity/capacity', capacity=True)
        except ReachedPrefix: pass
        else: raise AssertionError('Actual capacity body did not reach evidence boundary')
        check('actual capacity request prefix resolves original globals', [row[0] for row in capacity_events] == ['preflight', 'owned', 'mkdir', 'request_body'])
        body = capacity_events[-1][2]
        check('actual original numeric body32760P8T remains exact', len(body['prompt']) == 32760 and body['max_tokens'] == 8
            and body['seed'] == 42 and body['ignore_eos'] is True and body['return_token_ids'] is True)
    finally:
        scope.update(saved); sys.path[:] = old_path
    check('capacity dependencies and original request restored', all(scope[name] is value for name, value in saved.items()) and sys.path == old_path)
    check('framework/model/rollout modules absent', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')))
    paths = [Path(__file__), Path(supervisor.__file__), Path(reader.__file__), old_source,
        HERE / 'grpo31-base-remaining-execute-CLI-resume-20261008-CPU-proof-v1.json',
        HERE.parents[2] / 'grpo_workstation_lab/adapters/single5090_capacity_numeric_v1.py',
        HERE.parents[2] / 'grpo_workstation_lab/adapters/single5090_capacity_numeric_v2.py']
    result = dict(schema='grpo31_complete_original_execute_namespace_CPU_proof_v1', status='PASS', check_count=len(checks), checks=checks,
        reused_original_new_route_check_count=prior_result['check_count'], global_name_audits=audits,
        actual_execute_body_through_admission_and_real_partial_gate_exercised=True,
        original4GiB_resource_call_passively_exercised_without_real_limit_change=True,
        actual_capacity_request_body_before_HTTP_exercised=True, original_objective_execute_cleanup_lifetime_bodies_unchanged=True,
        previous_stub_dispatch_insufficient_disclosed=True, new_outcomes_or_native_values_read=False,
        GPU_HTTP_framework_service_optimizer_calls=0, source_sha256={str(path): sha(path) for path in paths},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__': main()
