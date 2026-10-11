"""Original TRAIN8 CURRENT reader bound to the actual nested queue projection.

No projected queue receipt is written. The real six-card parent receipt remains
the completion authority, and the original owner/attempt/numeric checks run.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v5'
original = __import__('baseline32k-large-grpo-cycle-task8-readout_v3-v2')
require, read, sha, pinned = original.audit.__globals__['require'], original.audit.__globals__['read'], original.audit.__globals__['sha'], original.audit.__globals__['pinned']


def archive_gate(spec):
    parent_job = pinned(spec['GPU_manifest'])
    actor = pinned(spec['GPU_admitted_plan'])
    require(Path(spec['GPU_manifest']['path']) == PARENT / 'job.json', 'Actual six-card queued parent job required')
    parent_plan_path = Path(parent_job['command'][parent_job['command'].index('--plan') + 1])
    parent = read(parent_plan_path)
    require(parent_job['source_sha256'] == {**parent['source_sha256'], str(parent_plan_path): sha(parent_plan_path)}
        and parent['original_collector_admitted_plan'] == spec['GPU_admitted_plan'], 'Real parent source/input closure')
    receipt = read(PARENT / 'receipt.json'); launch = read(PARENT / 'launch.json')
    require(receipt['exit_code'] == 0 and receipt['timed_out'] is False
        and receipt['gpus'] == launch['gpus'] == parent_job['gpus'] == list(range(6))
        and launch['job_sha256'] == sha(PARENT / 'job.json')
        and launch['source_sha256'] == parent_job['source_sha256']
        and launch['command'] == [part.replace('{output}', str(PARENT / 'worker')) for part in parent_job['command']]
        and parent_job['cpu_threads'] == 26 and parent_job['max_ram_gib'] == 152
        and parent_job['timeout_seconds'] == 3600 and parent_job['diagnostic_timing'] is True,
        'Actual bounded exclusive parent queue completion, never a fake four-card receipt')
    for path, digest in parent_job['source_sha256'].items():
        require(sha(path) == digest, 'Actual parent frozen source changed: ' + path)
    result = read(PARENT / 'worker/result.json')
    require(result['collection_phase_completed'] is True and result['error'] is None
        and result['cleanup_errors'] == [] and result['optimizer_steps'] == result['complete_cycles'] == 0,
        'Only actual successfully closed original collection phase')
    phase = PARENT / 'worker/collection-phase'
    projected, projection = read(phase / 'job.json'), read(phase / 'parent-projection.json')
    require(projection['independently_queued'] is False
        and projection['actual_parent_job'] == spec['GPU_manifest']
        and projection['actual_parent_launch'] == dict(path=str(PARENT / 'launch.json'), sha256=sha(PARENT / 'launch.json'))
        and projection['actual_exclusive_reservation'] == list(range(6))
        and projection['projected_job_sha256'] == sha(phase / 'job.json')
        and projected['gpus'] == [2, 3, 4, 5] and projected['cpu_threads'] == 21
        and projected['max_ram_gib'] == 144 and projected['timeout_seconds'] == 3600
        and projected['source_sha256'] == {**actor['source_sha256'], spec['GPU_admitted_plan']['path']: spec['GPU_admitted_plan']['sha256']},
        'Actual original phase projection retains four-card/21CPU resources and sources')
    handoff = PARENT / 'worker/actual-collector-handoff'
    child, config = read(handoff / 'actual-child.json'), read(handoff / 'config.json')
    request, ready = read(handoff / 'request.json'), read(handoff / 'ready.json')
    actual_command = [part.replace('{output}', str(phase / 'worker')) for part in projected['command']]
    require(child['command'] == actual_command
        and child['actual_root_parent_pid'] == config['parent_pid'] == launch['pid']
        and child['pid'] == child['current_identity']['pid'] == request['actual_collector_pid']
        == ready['actual_collector_pid'] == result['actual_collector_child_pid']
        and child['current_identity']['start_ticks'] == request['actual_collector_start_ticks']
        == ready['actual_collector_start_ticks']
        and request['actual_parent_pid'] == launch['pid']
        and request['actual_collector_source'] == projected['command'][1]
        and request['token'] == ready['token'] == config['token']
        and ready['counter_ready'] is True and request['RLIMIT_AS'] == [4*2**30, 4*2**30]
        and child['original_hard_RLIMIT_AS_bytes'] == 4*2**30
        and all(value == -1 or value >= 32*2**30 for value in child['outer_RLIMIT_AS']),
        'Actual original child PID/start/source/token and unchanged4GiB AS are retained under the real uncapped parent')
    counter_binding = read(PARENT / 'worker/actual-service-counter-binding.json')
    require(counter_binding['binding'] == request['actual_service_binding']
        and counter_binding['actual_collector'] == request
        and counter_binding['ready'] == ready['actual_counter_ready']
        and counter_binding['outer_RLIMIT_AS'] == child['outer_RLIMIT_AS'],
        'Actual original child-to-parent service binding and six-card readiness match')
    counters = read(PARENT / 'worker/large-counter-closure.json')['records']
    require(len(counters) == 6 and sorted(row['gpu'] for row in counters) == list(range(6))
        and all(row['exit_code'] == 0 and row['phase'] == 'acting-and-summary' for row in counters),
        'All six actual collection counters closed; this remains a collection scope')
    original_review = actor['root_source_admission']; pinned(original_review)
    expected = read(HERE / (original.supervisor.names(0) + '-preparation-v5.json'))
    require(set(actor) == set(expected) | {'root_source_admission'}
        and actor['default_off'] is False and actor['dispatch_admitted'] is True
        and all(actor[key] == value for key, value in expected.items()
                if key not in ('default_off', 'dispatch_admitted', 'source_sha256'))
        and all(actor['source_sha256'].get(path) == digest for path, digest in expected['source_sha256'].items()),
        'Exact independently prescribed original actor phase AP remains protected')
    return actor, projected, receipt


def prepared(epoch):
    require(epoch == 0, 'Only actual fresh TRAIN8 parent epoch0')
    namespace = original.prepared(epoch)
    namespace.update(JOB=PARENT / 'worker/collection-phase', archive_gate=archive_gate,
        GPU_PLAN=HERE / (original.supervisor.names(epoch) + '-admitted-plan-v5.json'),
        GPU_PREP=HERE / (original.supervisor.names(epoch) + '-preparation-v5.json'),
        MANIFEST_PREP=HERE / (original.supervisor.names(epoch) + '-manifest-preparation-v5.json'))
    return namespace


def audit_source():
    routes = __import__('baseline32k-large-grpo-cycle-task8-routes-v2')
    tree = routes.routed_tree('baseline32k-large-grpo-cycle-task8-readout-v2.py')[0]
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'audit')
    baseline = copy.deepcopy(function); changes = []
    for node in ast.walk(function):
        if isinstance(node, ast.BinOp) and ast.unparse(node) == "namespace['JOB'] / 'receipt.json'":
            changes.append((node, node.left)); node.left = ast.Name(id='_actual_parent_JOB', ctx=ast.Load())
    require(len(changes) == 2, 'Only two original GPU receipt references move to the real parent')
    rewritten = copy.deepcopy(function)
    for node, prior in changes:
        node.left = prior
    require(ast.dump(function) == ast.dump(baseline), 'Exact original audit inverse outside receipt location')
    namespace = dict(original.audit.__globals__, _actual_parent_JOB=PARENT)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[rewritten], type_ignores=[])),
                 __file__ + ':actual-parent-receipt', 'exec'), namespace)
    return namespace['audit']


audit = audit_source()


def admitted_path(spec, mode):
    suffix = mode
    if mode in ('chunk', 'join'):
        index = spec['attempt_index']; require(type(index) is int and 0 <= index < 6, 'Actual original earned attempt')
        suffix += '-attempt' + str(index)
    if mode == 'chunk':
        start = spec['call_start']; require(type(start) is int and 0 <= start < 60 and start % 8 == 0, 'Exact original call chunk')
        suffix += '-calls' + str(start)
    return HERE / ('baseline32k-large-grpo-cycle-parent-readout-' + suffix + '-admitted-v3.json')


def admission(spec, path, mode, epoch):
    require(epoch == 0 and path == admitted_path(spec, mode) and spec['default_off'] is False
        and spec['dispatch_admitted'] is True, 'Explicit root actual parent CPU readout admission')
    prep_path = HERE / ('baseline32k-large-grpo-cycle-parent-readout-' + mode + '-PREP-v3.json')
    prep = read(prep_path)
    additions = {'root_source_admission', 'GPU_manifest', 'GPU_admitted_plan'}
    if mode == 'chunk': additions |= {'observer_audit', 'attempt_index', 'call_start', 'call_count'}
    if mode == 'join': additions |= {'observer_audit', 'attempt_index', 'CURRENT_chunks'}
    require(set(spec) - set(prep) == additions, 'Only actual earned original readout evidence additions')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_admitted', 'source_sha256'):
            require(spec[key] == value, 'Protected CPU preparation field changed: ' + key)
    scalars = {'attempt_index', 'call_start', 'call_count', 'CURRENT_chunks'}
    for key in additions - scalars: pinned(spec[key])
    chunk_pins = {}
    if mode == 'join':
        require(type(spec['CURRENT_chunks']) is list, 'Ordered actual original CURRENT chunks')
        for item in spec['CURRENT_chunks']: pinned(item); chunk_pins[item['path']] = item['sha256']
    wanted = {**prep['source_sha256'], str(prep_path): sha(prep_path),
        **{spec[key]['path']: spec[key]['sha256'] for key in additions - scalars}, **chunk_pins}
    require(spec['source_sha256'] == wanted, 'Exact parent CPU source/earned input closure')
    for source, digest in wanted.items(): require(sha(source) == digest, 'Readout source changed: ' + source)


def main():
    body = original.prior.prior.main
    namespace = dict(body.__globals__, prepared=prepared, admission=admission, audit=audit)
    function = FunctionType(body.__code__, namespace, body.__name__, body.__defaults__, body.__closure__)
    function.__kwdefaults__ = body.__kwdefaults__
    return function()


if __name__ == '__main__': main()
