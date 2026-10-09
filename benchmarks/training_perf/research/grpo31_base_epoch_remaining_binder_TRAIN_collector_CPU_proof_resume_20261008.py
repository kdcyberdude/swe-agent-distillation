"""Passive original TRAIN execute and source-contract proof; no real services."""
import argparse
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

import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_TRAIN_readout_resume_20261008 as reader
import grpo31_base_epoch_remaining_binder_TRAIN_episode_resume_20261008 as entry
import grpo31_base_epoch_remaining_binder_TRAIN_cleanup_resume_20261008 as cleanup
import grpo31_base_epoch_remaining_binder_TRAIN_numeric_resume_20261008 as numeric

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHECKS = []


def check(name, condition):
    if not condition: raise AssertionError(name)
    CHECKS.append({'name': name, 'PASS': True})


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def reject(name, function):
    try: function()
    except (ValueError, KeyError, TypeError): check(name, True)
    else: raise AssertionError(name)


def plan_fixture():
    prior = json.loads((HERE / 'grpo31-base-epoch-group-seed5-resume-20261008-preparation-v5.json').read_text())
    prior.pop('prior_partial_group')
    packet = json.loads(worker.prepared(0)['d'].PLAN.read_text())
    prior.update(task={'task_number': 6, 'instance_id': 'rich_3882', 'partition': 'train'}, epoch_index=0,
        bounded_attempt_index=0, initial_completed_attempts=0, pending_attempt_indices=list(range(6)),
        group_contract_kind='grpo31_TRAIN_stable_policy_epoch_group_v1', episode_id='GRPO31TRAINRICH3882E0OCT08A',
        source_sha256={str(ROOT / name): digest for name, digest in packet['source_sha256'].items()},
        service_templates={name: {'path': str(HERE / (worker.names(0) + '-' + name + '-held-service-template-v1.json')),
            'sha256': sha(HERE / (worker.names(0) + '-' + name + '-held-service-template-v1.json'))} for name in ('acting', 'summary')})
    return prior


def execute_fixture(durations, fail_index=None):
    runtime = worker.prepared(0); d = runtime['d']; plan = plan_fixture(); written = {}; events = []
    sys.path[:0] = [str(d.LAB / 'orchestration'), str(d.ADAPTERS)]
    import qatservicev90_eval_parent_support_v1 as original_p
    import lease_run
    import fresh_grounded_K6_common_v1 as original_common
    manifests = {name: json.loads(Path(link['path']).read_text()) for name, link in plan['service_templates'].items()}
    clock = SimpleNamespace(now=time.monotonic())
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda seconds: setattr(clock, 'now', clock.now + seconds)
    states = {manifest['unit']: {'manifest': manifest, 'shows': 0, 'launched': False, 'closed': False,
        'pid': 10000 + i, 'start': 90000 + i, 'invocation': format(i + 1, '032x'),
        'bad_shows': 2 if role == 'summary' else 0, 'cmdline': manifest['command'][2:]}
        for i, (role, manifest) in enumerate(manifests.items())}
    class FakeOps(original_p.Ops):
        def run(self, command, *, timeout):
            state = states[command[3]]; state['shows'] += 1
            active = state['launched'] and not state['closed']
            row = {'ActiveState': 'active' if active else 'inactive', 'InvocationID': state['invocation'] if state['launched'] else '',
                'MainPID': str(state['pid']) if active else '0', 'ControlGroup': '/passive/' + command[3]}
            return SimpleNamespace(returncode=0, stdout='\n'.join(key + '=' + value for key, value in row.items()), stderr='')
        def cmdline(self, pid):
            state = next(value for value in states.values() if value['pid'] == pid)
            return ['/passive/taskset'] if state['shows'] <= state['bad_shows'] else state['cmdline']
        def start_ticks(self, pid):
            state = next(value for value in states.values() if value['pid'] == pid)
            return None if state['closed'] else state['start']
        def cgroup_pids(self, cgroup): return set()
        def terminate_exact_pid(self, *_): raise AssertionError('No actual or passive signal permitted')
    p = SimpleNamespace(Ops=FakeOps, identity=original_p.identity, terminal_owned=original_p.terminal_owned,
        _returned_invocation=original_p._returned_invocation)
    class PassivePath:
        def __init__(self, value): self.value = Path(value.value if isinstance(value, PassivePath) else value)
        def resolve(self): return self
        def mkdir(self, *, mode): events.append(('passive_mkdir', str(self.value)))
        def __truediv__(self, name): return PassivePath(self.value / name)
        def __str__(self): return str(self.value)
        def __fspath__(self): return str(self.value)
        def relative_to(self, root): return self.value.relative_to(root)
        def exists(self): return str(self.value) in written
    class PassiveSocket:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def bind(self, address): events.append(('passive_bind', address))
    class PassiveResponse:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *_): return False
    saved_d = {name: getattr(d, name) for name in ('read', 'write', 'sha', 'preflight', 'full_prefill_gate', 'common_namespace')}
    saved_owned = runtime['service'].owned
    saved_cleanup = cleanup.prepared_cleanup
    saved_known_time = worker.known_launch_identity.__globals__['time']
    saved_handlers = {kind: signal.getsignal(kind) for kind in (signal.SIGTERM, signal.SIGINT)}
    output = HERE / 'SYNTHETIC_ONLY_NO_WRITE_TRAIN_EXECUTE'
    with tempfile.TemporaryDirectory(prefix='grpo31-TRAIN-source-passive-') as temporary:
        temporary = Path(temporary)
        try:
            d.read = lambda path: copy.deepcopy(written[str(path)]) if str(path) in written else saved_d['read'](path)
            d.sha = lambda path: hashlib.sha256(json.dumps(written[str(path)], sort_keys=True).encode()).hexdigest() if str(path) in written else saved_d['sha'](path)
            def write(path, value):
                written[str(path)] = copy.deepcopy(value)
                if Path(str(path)).name == 'parent_owned_v1.json' and 'ATTEMPT' in str(path):
                    state = states[value['unit']]; index = state['attempt_index']; state['closed'] = True
                    clock.now += durations[index]
                    episode = {'status': 'failed' if index == fail_index else 'complete', 'rollout_index': index,
                        'seed': plan['seeds'][index], 'resolved': False, 'reward': 0,
                        'fixture_scope': 'SYNTHETIC_PASSIVE_NO_ACTUAL_REWARD_OR_EPISODE'}
                    written[str(Path(str(path)).parent / 'bounded-episode-result.json')] = {'result': episode}
            d.write = write
            d.preflight = lambda path, role: events.append(('passive_process_and_manifest_preflight', role))
            d.full_prefill_gate = lambda *args: events.append(('passive_native_capacity_boundary', args))
            common = SimpleNamespace(**dict(original_common.__dict__, validate_binding=lambda _: events.append(('passive_live_binding_boundary',))))
            d.common_namespace = lambda: common
            runtime['service'].owned = lambda path: events.append(('passive_live_service_boundary', str(path)))
            cleanup.prepared_cleanup = lambda: lambda **_: lambda path: {'reconciled': True, 'scope': 'PASSIVE_NO_DOCKER_ACTION'}
            worker.known_launch_identity.__globals__['time'] = clock
            runtime.update(support=lambda: (p, lease_run), queue_admission=lambda *_: (plan, {'SYNTHETIC_ONLY_root_queue': True}),
                Path=PassivePath, time=clock, socket=SimpleNamespace(socket=PassiveSocket),
                os=SimpleNamespace(sched_getaffinity=lambda _: set(range(21)), sched_setaffinity=lambda *args: events.append(('passive_affinity', args[1]))),
                urllib=SimpleNamespace(request=SimpleNamespace(urlopen=lambda *args, **kwargs: PassiveResponse()),
                    error=SimpleNamespace(URLError=OSError)),
                resource=SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS, RUSAGE_SELF=resource.RUSAGE_SELF,
                    setrlimit=lambda *args: events.append(('original_resource_limit', args)),
                    getrlimit=lambda _: (4 * 2**30, 4 * 2**30), getrusage=resource.getrusage),
                runtime_binding=lambda *_: {'scope': worker.SCOPE, 'policy': {'version': 'base', 'alias': common.MODEL,
                    'checkpoint': common.MODEL_SHA256}, 'acting': {'base_url': 'http://127.0.0.1:8081/v1',
                    'unit': manifests['acting']['unit'],
                    'artifact_root': manifests['acting']['resource_request']['artifact_root']},
                    'summary': {'base_url': 'http://127.0.0.1:8082/v1'}},
                cleanup_service=lambda support, owner, manifest, deadline: {'terminal_observed': True, 'PASSIVE_ONLY_no_signals': True},
                no_signal_drain=lambda support, manifest, deadline: {'terminal_observed': True, 'PASSIVE_ONLY_no_signals': True})
            def launch(command, **kwargs):
                if '--capacity' in command:
                    events.append(('actual_capacity_CLI_command', command)); clock.now += 10
                    written[str(Path(manifests['acting']['resource_request']['artifact_root']) / 'capacity/result.json')] = {'PASSIVE_ONLY': True}
                    return SimpleNamespace(returncode=0, stdout='', stderr='')
                unit = next(value.split('=', 1)[1] for value in command if value.startswith('--unit='))
                if unit not in states:
                    start = command.index('/usr/bin/env')
                    states[unit] = {'shows': 0, 'launched': False, 'closed': False, 'pid': 20000 + len(states),
                        'start': 99000 + len(states), 'invocation': format(len(states) + 1, '032x'), 'bad_shows': 0,
                        'cmdline': command[start + 1:], 'attempt_index': int(command[-1])}
                state = states[unit]; state['launched'] = True; events.append(('passive_launch', unit, command))
                return SimpleNamespace(returncode=0, stdout='', stderr='Running as unit: ' + unit + '; invocation ID: ' + state['invocation'] + '\n')
            runtime['subprocess'] = SimpleNamespace(run=launch)
            runtime['known_launch_identity'] = lambda support, unit, allowed, *, invocation, deadline, audit_path: worker.known_launch_identity(
                support, unit, allowed, invocation=invocation, deadline=deadline, audit_path=temporary / (unit + '.json'))
            try: runtime['execute'](PassivePath(output), HERE / 'SYNTHETIC_ONLY_NO_READ_TRAIN_PLAN.json')
            except ValueError as error:
                check('actual execute propagates failed child without qualification ' + repr(written.get(str(output / 'result.json'), {}).get('error')), fail_index is not None
                    and str(error) == 'Bounded genuine phase failed; retained failure cannot qualify full cycle')
            else: check('actual execute bounded completed epoch returns', fail_index is None)
            result = written[str(output / 'result.json')]
            check('actual resource call preserves original4GiB controller', ('original_resource_limit', (resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))) in events)
            check('actual service.build and exact actual held templates accepted', result['service_manifests'] == {name: dict(value, root_authorized_once=True) for name, value in manifests.items()})
            check('actual known owner capture stores both original p.identity owners', set(result['service_owners']) == {'acting', 'summary'})
            captures = [json.loads(path.read_text()) for path in temporary.iterdir()]
            check('every actual service and launched child captured before original deadline', all(value['failure'] is None
                and value['finished_monotonic'] <= value['deadline_monotonic'] and value['signals'] == 0 for value in captures))
            check('actual transient SUMMARY identity safely retried', next(value for value in captures if value['owner']['unit'] == manifests['summary']['unit'])['identity_ambiguity_count'] == 1)
            indices = [value['attempt_index'] for value in result['attempt_results']]
            expected = list(range(fail_index)) if fail_index is not None else list(range(6 if sum(durations) < 900 else 3))
            check('actual persistent loop collects exact complete prescribed prefix', indices == expected)
            check('actual original build includes allsix seeds with current attempt routing', all(
                [row['seed'] for row in written[value['manifest']['path']]['episodes']] == plan['seeds']
                and written[value['manifest']['path']]['bounded_attempt_index'] == value['attempt_index']
                and written[value['manifest']['path']]['episode_timeout_seconds'] == 1800
                and written[value['manifest']['path']]['combined_context_tokens'] == 32768
                and written[value['manifest']['path']]['proposal_output_max_tokens'] == 2048
                for value in result['attempt_results']))
            launches = [event for event in events if event[0] == 'passive_launch']
            check('actual services launch once for all attempts in epoch', len(launches) == 2 + len(expected) + int(fail_index is not None))
            check('actual pure launch command preserves actor/SUM lifetime and child bounds', all(
                '--property=RuntimeMaxSec=3300' in event[2] and '--property=TimeoutStopSec=30' in event[2] and '--property=MemoryMax=' + str(64 * 2**30) in event[2]
                for event in launches[:2]) and all('--property=RuntimeMaxSec=2040' in event[2]
                and '--property=CPUQuota=200%' in event[2] and '--property=MemoryMax=' + str(4 * 2**30) in event[2]
                and '--property=TimeoutStopSec=120' in event[2] for event in launches[2:]))
            check('actual fullcapacity subprocess uses retained capacity/manifest/output CLI', any(event[0] == 'actual_capacity_CLI_command'
                and event[1][1] == str(Path(worker.__file__).resolve()) and '--manifest' in event[1] and '--output' in event[1] for event in events))
            if fail_index is None and len(expected) < 6:
                stop = result['pending_budget_stop']
                check('actual original2340s margin stops before another attempt/reward', stop['next_attempt_index'] == 3
                    and stop['no_attempt_started'] is True and stop['reward_created'] is False
                    and stop['reason'] == 'BOTH actual services need full1800s attempt+validation+owned-drain margin')
            else: check('no spurious lifetime pending marker', result['pending_budget_stop'] is None)
            check('original finally closes services child and Docker boundaries', set(result['closures']) == {'acting', 'summary', 'episode', 'Docker'}
                and result['closures']['Docker']['reconciled'] is True)
            check('no real artifacts or services from passive execute', not output.exists()
                and all(not Path(value['resource_request']['artifact_root']).exists() for value in manifests.values()))
            return {'completed_indices': indices, 'pending_budget_stop': result['pending_budget_stop'],
                'retained_error': result['error'], 'simulated_wall_seconds': result['wall_seconds'],
                'scope': 'SYNTHETIC_PASSIVE_ORIGINAL_BODY_NO_ACTUAL_EPISODE_REWARD_OR_SERVICE'}
        finally:
            for name, value in saved_d.items(): setattr(d, name, value)
            runtime['service'].owned = saved_owned; cleanup.prepared_cleanup = saved_cleanup
            worker.known_launch_identity.__globals__['time'] = saved_known_time
            for kind, value in saved_handlers.items(): signal.signal(kind, value)


def CLI_checks():
    saved_argv = sys.argv; saved = worker.prepared; called = []
    try:
        worker.prepared = lambda epoch: {'execute': lambda output, plan: called.append(('run', epoch, output, plan)),
            'service': SimpleNamespace(request=lambda manifest, output, *, capacity: called.append(('capacity', manifest, output, capacity)))}
        with tempfile.TemporaryDirectory(prefix='grpo31-TRAIN-CLI-proof-') as directory:
            plan = Path(directory) / 'plan.json'; output = Path(directory) / 'output'; manifest = Path(directory) / 'manifest.json'
            for epoch in range(6):
                plan.write_text(json.dumps({'epoch_index': epoch}))
                sys.argv = ['proof', '--run', '--plan', str(plan), '--output', str(output)]; worker.main()
                check('actual argparse run dispatch epoch' + str(epoch), called[-1] == ('run', epoch, output.resolve(), plan.resolve()))
            sys.argv = ['proof', '--capacity', '--manifest', str(manifest), '--output', str(output)]; worker.main()
            check('actual argparse capacity dispatch uses manifest/output', called[-1] == ('capacity', manifest.resolve(), output.resolve(), True))
            sys.argv = ['proof']; stream = io.StringIO()
            with contextlib.redirect_stdout(stream): worker.main()
            check('actual argparse DEFAULT_OFF avoids prepare/actions', json.loads(stream.getvalue())['status'] == 'DEFAULT_OFF' and len(called) == 7)
    finally: sys.argv = saved_argv; worker.prepared = saved


def source_checks():
    plan = plan_fixture(); gate = worker.prescribed_gate(plan)
    check('actual prespec gate independently chooses originalTRAIN6 andsix seeds', gate['pending_attempt_indices'] == list(range(6)) and gate['planned_denominator'] == 6)
    for field, value in (('seeds', [0] * 6), ('pending_attempt_indices', [0, 2, 3, 4, 5]), ('task', {'task_number': 5, 'instance_id': 'fastapi_14301', 'partition': 'train'}), ('initial_completed_attempts', 1)):
        wrong = dict(plan, **{field: value}); reject('prespecified ' + field + ' cannot drift', lambda wrong=wrong: worker.prescribed_gate(wrong))
    reject('first TRAIN epoch cannot read future/old prefix', lambda: worker.prescribed_gate(dict(plan, prior_partial_group={})))
    for epoch in range(6):
        namespace = worker.prepared(epoch)
        for name, scope in (('worker', namespace), ('service', vars(namespace['service'])), ('authority', vars(namespace['d'])), ('episode', vars(entry))):
            check('all nested actual globals resolved ' + name + ' epoch' + str(epoch), not worker.original.unresolved_globals(scope)['missing'])
        scope = reader.prepared(epoch); scope.update(args_plan=None, args_output=None)
        check('all nested CPU reader globals resolved with actual declared CLI args epoch' + str(epoch), not worker.original.unresolved_globals(scope)['missing'])
        reader.bind_original_affinity(scope, epoch)
        check('original affinity guard accepts exact actual source index' + str(epoch), 'episode_affinity_gate' in scope)
    chunk_tree, seams = reader.chunk_tree()
    check('original CURRENT body has only declared chunk routes', seams == {'authority': 1, 'episode': 1, 'path': 1, 'indices': 7, 'slice': 1, 'coverage': 1, 'numeric': 1, 'status': 1})
    namespace = reader.prepared(0); namespace.update(args_plan=None, args_output=None, attempt_index=0, call_start=0, call_end=8,
        episode_handoff={}, reuse_numeric_gate=lambda *_: {})
    exec(compile(chunk_tree, __file__ + ':chunk', 'exec'), namespace)
    check('all actual original CURRENT chunk globals resolved', not worker.original.unresolved_globals(namespace)['missing'])
    check('observer cumulative ceiling covers six explicit healthy allowances', numeric.BYTE_LIMIT == 960 * 2**20
        and 6 * (60 * (2048 + 32) + 256) < 786432 and '786432' in ast.unparse(numeric._tree))
    roots = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu'
    rng_sources = [roots / 'model_runner.py', roots / 'sample/sampler.py', roots / 'sample/states.py', roots / 'sample/gumbel.py']
    runner = rng_sources[0].read_text(); sampler = rng_sources[1].read_text(); states_tree = ast.parse(rng_sources[2].read_text())
    sampling = next(node for node in states_tree.body if isinstance(node, ast.ClassDef) and node.name == 'SamplingStates')
    function = next(node for node in sampling.body if isinstance(node, ast.FunctionDef) and node.name == 'add_request')
    function.returns = None
    for argument in (*function.args.posonlyargs, *function.args.args): argument.annotation = None
    namespace = {'NO_LOGPROBS': -1, 'np': SimpleNamespace(random=SimpleNamespace(randint=lambda *_: (_ for _ in ()).throw(AssertionError('Explicit request seed must avoid shared random state'))))}
    exec(compile(ast.Module(body=[function], type_ignores=[]), __file__ + ':actual_sampling_seed', 'exec'), namespace)
    state = SimpleNamespace(vocab_size=262144, num_logprobs={}, seeds_set={})
    for name in ('temperature', 'top_p', 'top_k', 'min_p', 'seeds'): setattr(state, name, SimpleNamespace(np={}))
    for seed in (2026092900, 2026092901, 2026092900):
        namespace['add_request'](state, 0, SimpleNamespace(temperature=1, top_p=1, top_k=-1, min_p=0, seed=seed, logprobs=None))
        check('actual current V2 sampler writes exact fresh explicit seed ' + str(seed), state.seeds.np[0] == seed and state.seeds_set[0] is True)
    check('actual V2 runner fresh request routes samplingparams and removes old request state', 'self._remove_request(req_id)' in runner
        and 'self.sampler.add_request(' in runner and 'new_req_data.sampling_params' in runner)
    check('actual V2 explicit seed bypasses shared flashinfer RNG and uses perrequest gumbel seed/position',
        'or self.sampling_states.any_explicit_seed(idx_mapping_np)' in sampler and 'self.sampling_states.seeds.gpu' in sampler
        and 'gumbel_seed = tl.randint(seed, pos)' in rng_sources[3].read_text())
    return {str(path): sha(path) for path in rng_sources}


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46}); resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Source proof110s'))); signal.alarm(110)
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    check('CPU source proof CUDA empty', os.environ.get('CUDA_VISIBLE_DEVICES') == '')
    rng_pins = source_checks(); CLI_checks()
    fixtures = [execute_fixture([100] * 6), execute_fixture([200, 300, 460, 0, 0, 0]), execute_fixture([100] * 6, fail_index=1)]
    check('no framework imported', not any(name in sys.modules for name in reader.FORBIDDEN))
    proof_source = {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)}
    result = {'schema': 'grpo31_independent_TRAIN_persistent_original_execute_CPU_source_proof_v1', 'status': 'PASS',
        'proof_source': proof_source, 'checks': CHECKS, 'check_count': len(CHECKS), 'synthetic_passive_execute_fixtures': fixtures,
        'current_V2_sampler_RNG_source_pins': rng_pins,
        'GPU_HTTP_framework_real_service_real_Docker_real_episode_calls': 0, 'actual_TRAIN_outcomes_read': False,
        'scope': 'Actual original execute service.build/templates/knownowner/launch-command/capacity-command/prescribed-loop/lifetime/error/finally source with passive process/OS/livebinding/nativecapacity/queue/Docker boundaries. Actual V2 sampler add_request source executed on passive arrays. Original reader source/global/affinity/chunk seam checks only; real observer/CURRENT export pending actual outcomes.',
        'optimizer_admission': False, 'K6_admission': False, 'quality_admission': False,
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    check('bounded oneCPU/2GiB/110s', result['resources']['affinity'] == [46] and result['resources']['wall_seconds'] <= 110 and result['resources']['peak_RSS_bytes'] <= 2 * 2**30)
    result['check_count'] = len(CHECKS)
    with args.output.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'path': str(args.output), 'sha256': sha(args.output), 'check_count': len(CHECKS), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
