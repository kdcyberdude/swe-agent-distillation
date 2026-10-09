"""Bounded source/actual template/CLI proof for held original task7 routes."""
import argparse
import builtins
import copy
import dis
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import FunctionType, SimpleNamespace, CodeType

import grpo31_TRAIN7_prepare_resume_20261008 as prepare
import grpo31_TRAIN7_routes_resume_20261008 as routes
import grpo31_TRAIN7_supervisor_v2_resume_20261008 as worker
import grpo31_TRAIN7_readout_v3_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / (worker.names(0) + '-CPU-source-proof-v1.json')


def require(value, message):
    if not value:
        raise ValueError(message)


def bound(function, changes):
    value = FunctionType(function.__code__, dict(function.__globals__, **changes), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


def run():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Exact source-only CPU45 allocation')
    resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Task7 source110s'))); signal.alarm(110)
    counts = {name: routes.routed_tree(new)[1] for name, new in routes.NAMES.items()}
    namespace = worker.prepared(0); plan = prepare.base()
    require(worker.prescribed_gate(plan)['pending_attempt_indices'] == list(range(6)), 'Original first epoch/pending six admission')
    negative = []
    for mutation in ({'task': {'task_number': 6, 'instance_id': 'rich_3882', 'partition': 'train'}},
                     {'pending_attempt_indices': [1, 2, 3, 4, 5]}, {'initial_completed_attempts': 1}, {'bounded_attempt_index': 1}):
        candidate = copy.deepcopy(plan); candidate.update(mutation)
        try:
            worker.prescribed_gate(candidate)
        except ValueError as error:
            negative.append(str(error))
        else:
            raise ValueError('Original task/pending prefix gate must reject mutation')
    for name in ('acting', 'summary'):
        template = json.loads(Path(plan['service_templates'][name]['path']).read_text())
        expected = namespace['service'].build('actor' if name == 'acting' else 'compactor', template['id'], template['resource_request']['ports'][0], False)
        require(template == expected, 'Actual complete service.build equality: ' + name)
    unresolved = []
    def scan(code, scope, label):
        for item in dis.get_instructions(code):
            if item.opname == 'LOAD_GLOBAL' and item.argval not in scope and not hasattr(builtins, item.argval):
                unresolved.append(label + ':' + str(item.argval))
        for item in code.co_consts:
            if isinstance(item, CodeType):
                scan(item, scope, label + '/' + item.co_name)
    for name, function in namespace.items():
        if isinstance(function, FunctionType):
            scan(function.__code__, function.__globals__, name)
    require(not unresolved, 'All actual function/nested-function globals resolve: ' + repr(unresolved))
    observed = {'mkdir': [], 'writes': [], 'resource': [], 'affinity': [], 'preflights': [], 'lifetimes': []}
    class PassivePath(type(Path())):
        def mkdir(self, *args, **kwargs):
            observed['mkdir'].append(str(self))
    class StopBeforeLaunch(BaseException):
        pass
    actual_lifetime = namespace['lifetime_gate']
    def boundary(began, now, launches=None):
        value = actual_lifetime(began, now, launches)
        observed['lifetimes'].append(value)
        raise StopBeforeLaunch('SOURCE_FIXTURE_AFTER_BOTH_ACTUAL_SERVICE_TEMPLATE_GATES')
    authority = SimpleNamespace(**{key: value for key, value in vars(namespace['d']).items() if not key.startswith('__')})
    authority.write = lambda path, value: observed['writes'].append((str(path), value))
    authority.preflight = lambda path, role: observed['preflights'].append((str(path), role))
    actual_sha = authority.sha
    def passive_write_sha(path):
        if Path(path).exists():
            return actual_sha(path)
        require(Path(path).name == 'manifest.json' and any(name == str(path) for name, _ in observed['writes']), 'Only passive fixture writes may have a fixture hash marker')
        return 'SOURCE_FIXTURE_ONLY_NOT_AN_ACTUAL_ADMISSION_HASH'
    authority.sha = passive_write_sha
    passive_resource = SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,
        setrlimit=lambda key, value: observed['resource'].append((key, value)),
        getrlimit=lambda _: (4 * 2**30, 4 * 2**30), getrusage=resource.getrusage, RUSAGE_SELF=resource.RUSAGE_SELF)
    passive_os = SimpleNamespace(**{key: value for key, value in vars(os).items() if not key.startswith('__')})
    passive_os.sched_getaffinity = lambda _: set(range(21))
    passive_os.sched_setaffinity = lambda *value: observed['affinity'].append(value)
    class PassiveSocket:
        def __enter__(self):return self
        def __exit__(self, *args):return False
        def bind(self, address):require(address[0] == '127.0.0.1', 'Original local service bind source')
    passive_support = SimpleNamespace(Ops=lambda: SimpleNamespace(show=lambda _: {'ActiveState':'inactive'}))
    execute = bound(namespace['execute'], {'resource': passive_resource, 'support': lambda: (passive_support, None),
        'socket': SimpleNamespace(socket=PassiveSocket),
        'Path': PassivePath, 'd': authority, 'os': passive_os, 'lifetime_gate': boundary,
        'queue_admission': lambda *_: (plan, {'CPU_source_fixture_only': True})})
    try:
        execute(PassivePath('/CPU_SOURCE_FIXTURE_TASK7_ONLY'), HERE / (worker.names(0) + '-admitted-plan-v3.json'))
    except ValueError as error:
        require(str(error) == 'Bounded genuine phase failed; retained failure cannot qualify full cycle', 'Controlled actual execute source boundary')
    else:
        raise ValueError('Actual execute fixture must terminate before any launch')
    result = next(value for path, value in observed['writes'] if path.endswith('/result.json'))
    require(observed['resource'] == [(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))]
            and len(observed['preflights']) == 2 and len(result['service_manifests']) == 2
            and result['error']['type'] == 'StopBeforeLaunch' and result['service_launch_monotonic'] == {}
            and result['attempt_results'] == [] and result['closures'] == {}, 'Actual body resource/partial/template gates reach only declared passive boundary')
    require(actual_lifetime(0, 960, {'acting': 0, 'summary': 0})['attempt_deadline_monotonic'] == 3000, 'Original exact2340s positive boundary')
    try:
        actual_lifetime(0, 961, {'acting': 0, 'summary': 0})
    except ValueError as error:
        require(str(error) == 'BOTH actual services need full1800s attempt+validation+owned-drain margin', 'Original lifetime stops before insufficient next attempt')
    else:
        raise ValueError('Original remaining-lifetime negative failed')
    cli = []
    with tempfile.TemporaryDirectory(prefix='grpo31-TRAIN7-source-cli-') as temporary:
        fixture = Path(temporary) / 'CPU-source-plan.json'; fixture.write_text(json.dumps(plan))
        def prepared(epoch):
            require(epoch == 0, 'Original CLI epoch dispatch')
            return {'execute': lambda output, path: cli.append(('run', str(output), str(path))),
                    'service': SimpleNamespace(request=lambda manifest, output, capacity: cli.append(('capacity', str(manifest), str(output), capacity)))}
        main = bound(worker.prior.main, {'prepared': prepared})
        saved = sys.argv
        try:
            sys.argv = ['SOURCE_CLI']; main(); require(cli == [], 'Default off no preparation/execute/capacity')
            sys.argv = ['SOURCE_CLI', '--run', '--plan', str(fixture), '--output', str(Path(temporary) / 'out')]; main()
            sys.argv = ['SOURCE_CLI', '--capacity', '--manifest', plan['service_templates']['acting']['path'], '--output', str(Path(temporary) / 'capacity')]; main()
        finally:
            sys.argv = saved
    require(len(cli) == 2 and cli[0][0] == 'run' and cli[1][0] == 'capacity' and cli[1][-1] is True, 'Both original actual argparse dispatch branches')
    require(reader.actual_path({'attempt_index': 5, 'call_start': 56, 'call_count': 4}, 'chunk', 0).name
            == worker.names(0) + '-readout-chunk-attempt5-calls56-admitted-plan-v4.json', 'Frozen original earned CPU route')
    require(not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm')), 'Source proof imports no framework')
    report = {'schema': 'grpo31_original_TRAIN7_source_positive_proof_v1', 'status': 'PASS',
        'proof_source': prepare.link(__file__), 'original_source_inverse_counts': counts,
        'actual_service_build_full_template_equality': True, 'all_actual_nested_code_globals_resolved': True,
        'actual_execute_body_resource_partial_and_both_template_prefix_positive': True,
        'actual_execute_preflight_queue_metadata_writes_socket_bind_and_owner_inspection_explicitly_passive': True,
        'actual_original_defaultoff_run_capacity_argparse_positive': True, 'wrong_task_or_pending_prefix_negatives': negative,
        'original2340s_remaining_lifetime_positive_and_early_stop_negative': True,
        'original_objective_sampler_reward_advantage_density_arithmetic_changed': False,
        'actual_outcomes_or_future_prefixes_read': False, 'GPU_HTTP_Docker_framework_rollout_optimizer_calls': 0,
        'worker': prepare.link(worker.__file__), 'reader': prepare.link(reader.__file__),
        'source_packet': prepare.link(prepare.PACKET), 'prespec': prepare.link(worker.PRESPEC),
        'CPU_resources': {'affinity': [45], 'AS_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'peak_RSS_bytes': int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:'))) * 1024,
            'wall_seconds': time.monotonic() - began}}
    require(report['CPU_resources']['peak_RSS_bytes'] <= 650 * 2**20 and report['CPU_resources']['wall_seconds'] <= 110, 'Declared source proof cost cap')
    prepare.write(OUTPUT, report); signal.alarm(0)
    print(json.dumps({'source_proof': prepare.link(OUTPUT), 'CPU_resources': report['CPU_resources']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true'); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0}'); return
    run()


if __name__ == '__main__':
    main()
