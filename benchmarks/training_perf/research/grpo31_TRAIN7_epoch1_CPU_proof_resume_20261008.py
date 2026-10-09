"""Actual earned prefix and fresh epoch1 templates through original prelaunch body."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

import grpo31_TRAIN7_epoch1_prepare_resume_20261008 as prepare
from grpo31_TRAIN7_CPU_proof_resume_20261008 import bound, require


def run(prefix, authority):
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Exact source-only CPU45')
    resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Epoch1 source110s'))); signal.alarm(110)
    plan = json.loads(prepare.SKELETON.read_text())['plan']
    plan['prior_partial_group'] = dict(**prepare.link(prefix), source_admission=prepare.link(authority))
    handoff = prepare.worker.prescribed_gate(plan)
    require(handoff['completed_attempts_before_epoch'] == 1 and handoff['pending_attempt_indices'] == list(range(1, 6)), 'Exact earned prefix1')
    negatives = []
    for mutation in ({'pending_attempt_indices': [2, 3, 4, 5]}, {'initial_completed_attempts': 0}, {'bounded_attempt_index': 2}):
        candidate = copy.deepcopy(plan); candidate.update(mutation)
        try: prepare.worker.prescribed_gate(candidate)
        except ValueError as error: negatives.append(str(error))
        else: raise ValueError('Original earned-prefix suffix guard must reject mutation')
    namespace = prepare.worker.prepared(1)
    observed = dict(writes=[], preflights=[], resource=[], lifetimes=[])
    class PassivePath(type(Path())):
        def mkdir(self, *args, **kwargs): pass
    class StopBeforeLaunch(BaseException): pass
    lifetime = namespace['lifetime_gate']
    def boundary(*args, **kwargs):
        observed['lifetimes'].append(lifetime(*args, **kwargs))
        raise StopBeforeLaunch('SOURCE_ONLY_AFTER_REAL_PREFIX_AND_BOTH_FRESH_TEMPLATE_GATES')
    d = SimpleNamespace(**{key: value for key, value in vars(namespace['d']).items() if not key.startswith('__')})
    d.write = lambda path, value: observed['writes'].append((str(path), value))
    d.preflight = lambda path, role: observed['preflights'].append((str(path), role))
    actual_sha = d.sha
    def passive_sha(path):
        if Path(path).exists(): return actual_sha(path)
        require(Path(path).name == 'manifest.json' and any(name == str(path) for name, _ in observed['writes']), 'Only explicit passive manifest writes')
        return 'SOURCE_FIXTURE_NOT_ACTUAL_ADMISSION_SHA'
    d.sha = passive_sha
    passive_resource = SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,
        setrlimit=lambda *args: observed['resource'].append(args),
        getrlimit=lambda _: (4 * 2**30, 4 * 2**30), getrusage=resource.getrusage, RUSAGE_SELF=resource.RUSAGE_SELF)
    passive_os = SimpleNamespace(**{key: value for key, value in vars(os).items() if not key.startswith('__')})
    passive_os.sched_getaffinity = lambda _: set(range(21)); passive_os.sched_setaffinity = lambda *_: None
    class PassiveSocket:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def bind(self, address): require(address[0] == '127.0.0.1', 'Original local bind')
    support = SimpleNamespace(Ops=lambda: SimpleNamespace(show=lambda _: {'ActiveState': 'inactive'}))
    execute = bound(namespace['execute'], dict(resource=passive_resource, Path=PassivePath, d=d, os=passive_os,
        support=lambda: (support, None), socket=SimpleNamespace(socket=PassiveSocket), lifetime_gate=boundary,
        queue_admission=lambda *_: (plan, {'source_fixture_only': True})))
    try: execute(PassivePath('/SOURCE_ONLY_TRAIN7_EPOCH1'), prepare.HERE / (prepare.PREFIX + '-admitted-plan-v3.json'))
    except ValueError as error: require(str(error) == 'Bounded genuine phase failed; retained failure cannot qualify full cycle', 'Declared actual-body stopping boundary')
    else: raise ValueError('Actual execute must stop before launch')
    result = next(value for path, value in observed['writes'] if path.endswith('/result.json'))
    require(result['error']['type'] == 'StopBeforeLaunch' and result['service_launch_monotonic'] == {}
        and result['closures'] == {} and result['attempt_results'] == []
        and len(observed['preflights']) == len(result['service_manifests']) == 2
        and observed['resource'] == [(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))], 'Real prefix/resource/both service.build gates before any launch')
    require(lifetime(0, 960, {'acting': 0, 'summary': 0})['attempt_deadline_monotonic'] == 3000, 'Original2340s margin positive')
    try: lifetime(0, 961, {'acting': 0, 'summary': 0})
    except ValueError as error: require(str(error) == 'BOTH actual services need full1800s attempt+validation+owned-drain margin', 'Original insufficient-lifetime cutoff')
    else: raise ValueError('Original early cutoff must reject')
    require(not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm')), 'No framework imports')
    rss = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:'))) * 1024
    require(rss <= 650 * 2**20 and time.monotonic() - began <= 110, 'Declared bounded CPU source proof')
    report = dict(status='PASS', schema='grpo31_TRAIN7_original_epoch1_source_proof_v1',
        proof_source=prepare.link(__file__), earned_prefix=plan['prior_partial_group'],
        original_prefix_gate=handoff, wrong_pending_suffix_negatives=negatives,
        actual_execute_resource_prefix_and_both_complete_service_build_templates=True,
        all_expensive_preflights_ownership_socket_writes_explicitly_passive=True,
        original2340s_margin_and_insufficient_lifetime_cutoff=True,
        reused_original_positive_CLI_namespace_and_route_proof=prepare.link(prepare.HERE / (prepare.OLD + '-CPU-source-proof-v1.json')),
        original_arithmetic_limits_owner_cleanup_unchanged=True, GPU_HTTP_Docker_framework_calls=0,
        CPU_resources=dict(affinity=[45], AS_bytes=2**31, peak_RSS_bytes=rss, wall_seconds=time.monotonic()-began))
    output = prepare.HERE / (prepare.PREFIX + '-CPU-source-proof-v1.json')
    print(json.dumps(prepare.write(output, report))); signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--prefix', type=Path); parser.add_argument('--authority', type=Path); args = parser.parse_args()
    if not args.run: print('DEFAULT_OFF'); return
    if args.prefix is None or args.authority is None: raise ValueError('Actual earned prefix and root authority required')
    run(args.prefix.resolve(), args.authority.resolve())


if __name__ == '__main__': main()
