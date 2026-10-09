"""Bounded original CURRENT chunks and streamed complete TRAIN epoch audit."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import grpo31_base_epoch_remaining_binder_seed5_readout_v7_resume_20261008 as original
import grpo31_base_epoch_remaining_binder_TRAIN_authority_resume_20261008 as authority
import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_resume_20261008 as supervisor
import grpo31_genuine_readout_v3_resume_20261008 as numeric_original
import grpo31_base_epoch_next_readout_resume_20261008 as original_tree
import grpo31_base_epoch_group_readout_v2_resume_20261008 as affinity_original

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FORBIDDEN = ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')
CHUNK_CALLS = 8


def require(value, message):
    if not value: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(link):
    require(set(link) == {'path', 'sha256'} and sha(link['path']) == link['sha256'], 'Pinned original TRAIN evidence changed')
    return read(link['path'])


def numeric_gate(binding, capacity):
    function = numeric_original.numeric_episode_gate
    code = function.__code__.replace(co_consts=tuple(960 * 2**20 if x == 160 * 2**20 else 786432 if x == 131072 else x
        for x in function.__code__.co_consts))
    from types import FunctionType
    function = FunctionType(code, dict(function.__globals__, sha=sha), function.__name__, function.__defaults__, function.__closure__)
    function.__kwdefaults__ = numeric_original.numeric_episode_gate.__kwdefaults__
    result = function(binding, capacity)
    require(result['row_limit'] == 786432 and result['byte_limit'] == 960 * 2**20, 'Exact cumulative epoch observer ceilings')
    return result


def prepared(epoch):
    namespace = original.prepared(5); prefix = supervisor.names(epoch)
    namespace.update(__file__=str(Path(supervisor.__file__).resolve()),
        JOB=ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / ('grpo31_TRAIN_rich3882_epoch' + str(epoch) + '_resume_20261008_v1'),
        GPU_PLAN=HERE / (prefix + '-admitted-plan-v2.json'), GPU_PREP=HERE / (prefix + '-preparation-v1.json'),
        MANIFEST_PREP=HERE / (prefix + '-manifest-preparation-v1.json'))
    tree, _ = original.prior.prior.archive_tree(5)
    seams = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'grpo31_base_epoch_next_supervisor_v3_resume_20261008.py':
            node.value = Path(supervisor.__file__).name; seams += 1
    require(seams == 1, 'Exactly one typed TRAIN original archive worker route')
    exec(compile(tree, __file__ + ':original_archive', 'exec'), namespace)
    return namespace


def bind_original_affinity(namespace, index):
    tree = copy.deepcopy(affinity_original._affinity_tree); seams = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in ('bounded_attempt_index', 'requested_attempt_index') and isinstance(node.value, ast.Constant) and node.value.value == 1:
            node.value.value = index; seams += 1
        if isinstance(node, ast.Compare) and ast.unparse(node) == "manifest['bounded_attempt_index'] != 1":
            node.comparators[0].value = index; seams += 1
    require(seams == 3, 'Exactly original requested/bounded/current-index affinity routes')
    exec(compile(ast.fix_missing_locations(tree), __file__ + ':actual_original_affinity', 'exec'), namespace)


def audit(spec, namespace):
    plan, job, receipt = namespace['archive_gate'](spec)
    phase = namespace['complete_result_gate'](read(namespace['JOB'] / 'worker/result.json'))
    require(phase['group_contract_kind'] == 'grpo31_TRAIN_stable_policy_epoch_group_v1', 'Explicit TRAIN epoch result contract required')
    require(read(namespace['JOB'] / 'worker/prior-partial-handoff.json') == supervisor.prescribed_gate(plan), 'Actual independent pending suffix admission')
    binding = read(namespace['JOB'] / 'worker/genuine-binding.json'); authority.validate_binding(binding, live=False)
    require(binding['scope'] == supervisor.SCOPE, 'No inherited one-attempt BASE epoch reinterpretation')
    for role in ('acting', 'summary'):
        template = pinned(plan['service_templates'][role]); artifact = Path(binding[role]['artifact_root'])
        require(read(artifact / 'manifest.json') == dict(template, root_authorized_once=True)
            and phase['service_manifests'][role] == read(artifact / 'manifest.json')
            and phase['service_owners'][role] == binding[role]['original_service_owner'] == read(artifact / 'parent_owned_v1.json'),
            'Actual same immutable service manifest/owner for every attempt')
        capture = read(artifact / 'owner-identity-capture-v1.json')
        require(capture['owner'] == {key: binding[role]['original_service_owner'][key] for key in capture['owner']}
            and capture['failure'] is None and capture['signals'] == 0
            and capture['finished_monotonic'] <= capture['deadline_monotonic'], 'Original exact known-launch capture boundaries')
        attempt = read(artifact / 'parent_launch_attempt.json')
        require(attempt['hard_lifetime_seconds'] == 3300 and attempt['hard_stop_seconds'] == 30
            and attempt['service_launch_monotonic'] == phase['service_launch_monotonic'][role], 'Original service hard envelopes')
        namespace['service_affinity_gate'](binding[role], attempt)
        for flag in ('--property=RuntimeMaxSec=3300', '--property=TimeoutStopSec=30', '--property=CPUQuota=800%',
            '--property=MemoryMax=' + str(64 * 2**30), '--property=MemorySwapMax=0', '--property=KillMode=control-group', '--property=Restart=no'):
            require(flag in attempt['argv'], 'Actual original service cap missing: ' + flag)
    capacity_link = {'path': str(Path(binding['acting']['artifact_root']) / 'capacity/result.json')}
    capacity_link['sha256'] = sha(capacity_link['path'])
    capacity = authority.full_prefill_gate(capacity_link, Path(binding['acting']['artifact_root']) / 'manifest.json')
    memory = numeric_gate(binding, capacity)
    completed = phase['attempt_results']; start = plan['bounded_attempt_index']
    require(completed and [item['attempt_index'] for item in completed] == list(range(start, start + len(completed)))
        and start + len(completed) <= 6, 'Only original contiguous completed prefix can be exported')
    episodes = []
    for item in completed:
        index = item['attempt_index']; manifest = pinned(item['manifest']); actual = pinned(item['bounded_result'])['result']
        out = Path(item['manifest']['path']).parent
        require(out == authority.LAB / 'experiments' / (plan['episode_id'] + 'ATTEMPT' + str(index))
            and manifest['binding'] == binding and manifest['bounded_attempt_index'] == index
            and [row['seed'] for row in manifest['episodes']] == plan['seeds']
            and actual == item['actual_original_episode_result'] and actual['status'] == 'complete'
            and actual['rollout_index'] == index and actual['seed'] == plan['seeds'][index]
            and type(actual['resolved']) is bool and actual['reward'] == int(actual['resolved'])
            and actual['Docker_cleanup_verified'] is True, 'Real independently reset original complete attempt and grader reward')
        lifetime = read(out / 'attempt-lifetime-admission.json')
        require(lifetime == item['actual_lifetime'] and lifetime['service_launch_monotonic'] == phase['service_launch_monotonic']
            and all(launch + 3300 >= lifetime['attempt_started_monotonic'] + 2340 for launch in phase['service_launch_monotonic'].values())
            and lifetime['attempt_deadline_monotonic'] == lifetime['attempt_started_monotonic'] + 2040,
            'Every actual attempt admitted under unchanged full lifetimes')
        properties = read(out / 'actual-episode-properties.json'); caps = properties['actual_properties']
        require(caps['MemoryMax'] == str(4 * 2**30) and caps['MemorySwapMax'] == '0' and caps['CPUQuotaPerSecUSec'] == '2s'
            and caps['KillMode'] == 'control-group' and caps['Restart'] == 'no'
            and len(properties['CPU_affinity']) == 2 and properties['CUDA_VISIBLE_DEVICES'] == '', 'Actual original per-attempt child caps')
        require(read(out / 'actual-terminal-owned.json') == item['terminal_owned']
            and item['terminal_owned']['main_pid'] == 0 and item['terminal_owned']['state'] in ('inactive', 'failed'), 'Each prior child actually terminal')
        bind_original_affinity(namespace, index)
        namespace['episode_affinity_gate'](read(out / 'actual-pre-episode-controls.json'), properties,
            read(out / 'parent_owned_v1.json'), manifest, out)
        for path, digest in actual['raw_source_sha256'].items(): require(sha(path) == digest, 'Original raw attempt capture changed')
        require(0 < actual['all_agent_calls'] <= 60 and 0 < actual['all_agent_actions'] <= 60 * 2048, 'Original attempt action ceiling')
        episodes.append({'attempt_index': index, 'seed': actual['seed'], 'reward': actual['reward'],
            'calls': actual['all_agent_calls'], 'actions': actual['all_agent_actions'], 'manifest': item['manifest'],
            'bounded_result': item['bounded_result'], 'required_call_chunks': list(range((actual['all_agent_calls'] + CHUNK_CALLS - 1) // CHUNK_CALLS))})
    return {'schema': 'grpo31_TRAIN_complete_epoch_CPU_audit_v1', 'status': 'ACTUAL_CLOSED_ORIGINAL_TRAIN_EPOCH_AUDITED',
        'GPU_manifest': spec['GPU_manifest'], 'GPU_admitted_plan': spec['GPU_admitted_plan'], 'root_source_admission': spec['root_source_admission'],
        'GPU_receipt': {'path': str(namespace['JOB'] / 'receipt.json'), 'sha256': sha(namespace['JOB'] / 'receipt.json')},
        'phase_result': {'path': str(namespace['JOB'] / 'worker/result.json'), 'sha256': sha(namespace['JOB'] / 'worker/result.json')},
        'binding': binding, 'capacity': capacity_link, 'numeric_epoch_memory': memory, 'episodes': episodes,
        'pending_budget_stop': phase['pending_budget_stop'], 'planned_group_denominator': 6,
        'native_CURRENT_chunks_pending': True, 'optimizer_admission': False, 'quality_admission': False}


def chunk_tree():
    value = copy.deepcopy(original_tree.tree(2)[0])
    # Obtain the original strict assess body without a second implementation.
    function = next(node for node in value.body if isinstance(node, ast.FunctionDef) and node.name == 'assess')
    seams = {'authority': 0, 'episode': 0, 'path': 0, 'indices': 0, 'slice': 0, 'coverage': 0, 'numeric': 0, 'status': 0}
    for node in ast.walk(function):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'grpo31_genuine_authority_v2_resume_20261008':
                    alias.name = 'grpo31_base_epoch_remaining_binder_TRAIN_authority_resume_20261008'; seams['authority'] += 1
        if isinstance(node, ast.Assign) and ast.unparse(node).startswith("episode_out = Path(result['episode_directory'])"):
            node.value = ast.parse("Path(episode_handoff['manifest']['path']).parent", mode='eval').body; seams['episode'] += 1
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and ast.unparse(node) == "authority.LAB / 'experiments' / plan['episode_id']":
            node.right = ast.parse("plan['episode_id'] + 'ATTEMPT' + str(attempt_index)", mode='eval').body; seams['path'] += 1
        if isinstance(node, ast.Subscript) and ast.unparse(node) in ("manifest['episodes'][2]", "plan['seeds'][2]"):
            node.slice = ast.Name(id='attempt_index', ctx=ast.Load()); seams['indices'] += 1
        if isinstance(node, ast.Compare) and ast.unparse(node) in ("manifest['bounded_attempt_index'] == 2", "actual['rollout_index'] == 2"):
            node.comparators[0] = ast.Name(id='attempt_index', ctx=ast.Load()); seams['indices'] += 1
        if isinstance(node, ast.For) and ast.unparse(node.iter) == 'enumerate(zip(agents, learning, cases, strict=True))':
            node.iter = ast.parse('enumerate(list(zip(agents, learning, cases, strict=True))[call_start:call_end], start=call_start)', mode='eval').body; seams['slice'] += 1
        if isinstance(node, ast.Compare) and ast.unparse(node) == "sum((c['actions'] for c in densities)) == actual['all_agent_actions']":
            node.comparators[0] = ast.parse("sum(len(case['generated']) for case in cases[call_start:call_end])", mode='eval').body; seams['coverage'] += 1
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'numeric_episode_gate':
            node.func = ast.Name(id='reuse_numeric_gate', ctx=ast.Load()); seams['numeric'] += 1
        if isinstance(node, ast.Constant) and node.value == 'ONE_ORIGINAL_EPISODE_DUAL_SCOPE_AND_ALL_ACTION_NATIVE_DENSITY_ADMITTED':
            node.value = 'ACTUAL_ORIGINAL_TRAIN_CURRENT_CHUNK_EXPORTED'; seams['status'] += 1
    if not (all(seams[key] == 1 for key in seams if key != 'indices') and seams['indices'] == 7):
        raise ValueError('Exact unchanged original chunk metadata/slicing seams required: ' + repr(seams))
    return ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), seams


def export_chunk(spec, namespace):
    evidence = pinned(spec['observer_audit']); index = spec['attempt_index']; call_start = spec['call_start']; count = spec['call_count']
    require(evidence['status'] == 'ACTUAL_CLOSED_ORIGINAL_TRAIN_EPOCH_AUDITED'
        and evidence['GPU_manifest'] == spec['GPU_manifest'] and evidence['GPU_admitted_plan'] == spec['GPU_admitted_plan']
        and type(call_start) is int and call_start >= 0 and call_start % CHUNK_CALLS == 0
        and type(count) is int and 1 <= count <= CHUNK_CALLS, 'Only actual audited bounded CURRENT chunk')
    rows = [item for item in evidence['episodes'] if item['attempt_index'] == index]
    require(len(rows) == 1 and count == min(CHUNK_CALLS, rows[0]['calls'] - call_start), 'Exact earned original call suffix/chunk count')
    phase = pinned(evidence['phase_result']); handoffs = [item for item in phase['attempt_results'] if item['attempt_index'] == index]
    require(len(handoffs) == 1, 'Exact original epoch attempt handoff')
    pinned(evidence['GPU_receipt']); memory = evidence['numeric_epoch_memory']
    require(sha(memory['path']) == memory['sha256'], 'Same complete observer evidence, no native source change')
    namespace.update(args_plan=Path(spec['__admitted_plan_path']), args_output=Path(spec['__output']),
        attempt_index=index, call_start=call_start, call_end=call_start + count, episode_handoff=handoffs[0],
        reuse_numeric_gate=lambda *_: memory)
    bind_original_affinity(namespace, index)
    tree, _ = chunk_tree(); exec(compile(tree, __file__ + ':original_CURRENT_chunk', 'exec'), namespace)
    from grpo31_base_epoch_group_readout_resume_20261008 import observe, digest
    result, episode, calls = observe(namespace['assess'], authority, namespace)
    require(episode == handoffs[0]['actual_original_episode_result'] and len(calls) == count
        and [row['case']['episode_segment_index'] for row in calls] == list(range(call_start, call_start + count)),
        'Exact original returned episode/CURRENT objects and contiguous selected call coverage')
    return {'schema': 'grpo31_TRAIN_epoch_original_CURRENT_chunk_v1', 'status': 'ACTUAL_ORIGINAL_TRAIN_CURRENT_CHUNK_EXPORTED',
        'epoch_index': spec['epoch_index'], 'attempt_index': index, 'call_start': call_start, 'call_count': count,
        'binding_sha256': digest(evidence['binding']), 'observer_audit': spec['observer_audit'], 'episode': episode,
        'calls': calls, 'original_reader_result': result, 'all_episode_density_qualified': False,
        'SUMMARY_density_qualified': False, 'optimizer_admission': False, 'quality_admission': False}


def join_chunks(spec):
    evidence = pinned(spec['observer_audit']); index = spec['attempt_index']; links = spec['CURRENT_chunks']
    require(type(links) is list and 1 <= len(links) <= 8, 'Only complete bounded actual call chunks')
    rows = [item for item in evidence['episodes'] if item['attempt_index'] == index]
    require(len(rows) == 1 and len(links) == len(rows[0]['required_call_chunks']), 'Every earned original call chunk required')
    phase = pinned(evidence['phase_result']); item = next(row for row in phase['attempt_results'] if row['attempt_index'] == index)
    episode = pinned(item['bounded_result'])['result']; binding = evidence['binding']; calls = []
    from grpo31_base_epoch_group_readout_resume_20261008 import digest
    for ordinal, link in enumerate(links):
        chunk = pinned(link); pinned(chunk['CPU_plan'])
        require(chunk['schema'] == 'grpo31_TRAIN_epoch_original_CURRENT_chunk_v1'
            and chunk['status'] == 'ACTUAL_ORIGINAL_TRAIN_CURRENT_CHUNK_EXPORTED'
            and chunk['epoch_index'] == spec['epoch_index'] and chunk['attempt_index'] == index
            and chunk['call_start'] == ordinal * CHUNK_CALLS
            and chunk['call_count'] == min(CHUNK_CALLS, episode['all_agent_calls'] - ordinal * CHUNK_CALLS)
            and chunk['observer_audit'] == spec['observer_audit'] and chunk['episode'] == episode
            and chunk['binding_sha256'] == digest(binding), 'Only exact same original epoch/attempt/CURRENT ranges')
        require(chunk['CPU_resources']['wall_seconds'] <= 110 and chunk['CPU_resources']['peak_RSS_bytes'] <= 2 * 2**30,
            'Every retained CPU chunk meets the original resource cap')
        calls.extend(chunk['calls'])
    require(len(calls) == episode['all_agent_calls'] and sum(len(call['case']['generated']) for call in calls) == episode['all_agent_actions'],
        'No missed/duplicated original calls or actions in the complete CURRENT export')
    value = {'schema': 'grpo31_archived_BASE_case_CURRENT_export_v1', 'status': 'ORIGINAL_BASE_CASE_CURRENT_EXPORTED',
        'attempt_index': index, 'seed': episode['seed'], 'instance_id': 'rich_3882', 'policy': binding['policy'],
        'binding': binding, 'binding_sha256': digest(binding), 'episode': episode, 'calls': calls,
        'source_sha256': spec['source_sha256'], 'plan_sha256': sha(spec['__admitted_plan_path']),
        'same_attempt_counted_once': True, 'passive_wrappers_restored': True, 'new_HTTP_requests': 0,
        'new_rollouts': 0, 'new_optimizer_steps': 0, 'original_GPU_completion_promoted': False,
        'original_GPU_receipt_status': 'COMPLETED_ORIGINAL_TYPED_TRAIN_POLICY_EPOCH',
        'summary_calls': len(episode['request_ids']) - len(calls), 'summary_density_qualified': False,
        'K6_admission': False, 'optimizer_admission': False, 'full_cycle_admission': False, 'quality_admission': False,
        'automatic_promotion': False, 'observer_audit': spec['observer_audit'], 'CURRENT_chunks': links,
        'group_contract_kind': 'grpo31_TRAIN_stable_policy_epoch_group_v1',
        'original_task5_six_distinct_epoch_qualification_inherited': False,
        'density_scope': 'All actual original ACTING CURRENT selected actions; shared backbone. Independent full-policy forward and SUMMARY density unqualified.'}
    import grpo31_base_epoch_remaining_binder_TRAIN_stable_epoch_resume_20261008 as stable
    stable.source_namespace()['validate_attempt'](value, index, binding['policy'], 'rich_3882')
    return value


def admission(spec, path, mode, epoch):
    prefix = supervisor.names(epoch); prep = HERE / (prefix + '-readout-' + mode + '-preparation-v1.json')
    expected = HERE / (prefix + '-readout-' + mode + '-admitted-plan-v2.json')
    prepared = read(prep)
    require(path == expected and spec['default_off'] is False and spec['dispatch_admitted'] is True, 'Exact root CPU TRAIN admission')
    additions = {'root_source_admission', 'GPU_manifest', 'GPU_admitted_plan'}
    if mode == 'chunk': additions |= {'observer_audit', 'attempt_index', 'call_start', 'call_count'}
    if mode == 'join': additions |= {'observer_audit', 'attempt_index', 'CURRENT_chunks'}
    require(set(spec) - set(prepared) == additions, 'Only declared actual root CPU bindings may be appended')
    for key, value in prepared.items():
        if key not in ('default_off', 'dispatch_admitted', 'source_sha256'): require(spec[key] == value, 'Protected TRAIN CPU field changed: ' + key)
    scalar_fields = {'attempt_index', 'call_start', 'call_count', 'CURRENT_chunks'}
    for key in additions - scalar_fields: pinned(spec[key])
    chunk_pins = {}
    if mode == 'join':
        require(type(spec['CURRENT_chunks']) is list, 'Actual ordered complete CURRENT chunk links')
        for link in spec['CURRENT_chunks']: pinned(link); chunk_pins[link['path']] = link['sha256']
    wanted = {**prepared['source_sha256'], str(prep): sha(prep),
        **{spec[key]['path']: spec[key]['sha256'] for key in additions - scalar_fields}, **chunk_pins}
    require(spec['source_sha256'] == wanted, 'Exact original CPU source/earned evidence closure')
    for name, digest in wanted.items(): require(sha(name) == digest, 'Frozen TRAIN CPU source changed: ' + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--mode', choices=('audit', 'chunk', 'join')); parser.add_argument('--epoch', type=int)
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"payload_reads":0}'); return
    require(args.mode and args.epoch is not None and args.plan and args.output, 'Exact admitted bounded CPU mode/epoch/paths required')
    began = time.monotonic(); affinity = sorted(os.sched_getaffinity(0)); require(1 <= len(affinity) <= 2, 'Root selected at most two CPU cores')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'No visible CUDA in original CPU readout')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Bounded original TRAIN CPU110s'))); signal.alarm(110)
    require(args.output.resolve().parent == HERE and not args.output.exists(), 'Append-only actual CPU result')
    spec = read(args.plan); admission(spec, args.plan.resolve(), args.mode, args.epoch)
    namespace = prepared(args.epoch); spec.update(__admitted_plan_path=str(args.plan.resolve()), __output=str(args.output.resolve()))
    result = audit(spec, namespace) if args.mode == 'audit' else export_chunk(spec, namespace) if args.mode == 'chunk' else join_chunks(spec)
    result['CPU_plan'] = {'path': str(args.plan.resolve()), 'sha256': sha(args.plan)}
    require(not any(name in sys.modules for name in FORBIDDEN), 'Original CPU reader imports no framework')
    result['CPU_resources'] = {'affinity': affinity, 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'GPU_HTTP_framework_calls': 0}
    require(result['CPU_resources']['wall_seconds'] <= 110 and result['CPU_resources']['peak_RSS_bytes'] <= 2 * 2**30, 'Strict original CPU cost cap')
    with args.output.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__': main()
