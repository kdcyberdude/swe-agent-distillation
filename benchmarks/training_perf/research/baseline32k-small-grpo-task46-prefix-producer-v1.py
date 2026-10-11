"""Root-only paid TRAIN46 prefix recovery; no actor, Docker, GPU or admission.

Actual payload reads are restricted to the opted-in CPU46 execution. The tool
reuses original segment/record source and native per-call density validators.
It cannot validate a complete K6 group until the remaining actual index5 exists.
"""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKER = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN46-fullcycle-v10/worker'
GRADE = ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task46-candidate-grader-v2'
EPISODE = HERE/'e2b_public_episode_v1.py'
EPISODE_SHA = 'e9b2411a09bfe79cbc049e59ac89327825b763533e088f64fb894f43576ea418'
LEAF = HERE/'baseline32k-small-grpo-task46-resume-epoch-v1.py'
LEAF_SHA = 'd2e3ca9ec594eb327226ca2b21cdf936edfca4caa6a0d3c5f568f9ca98d67512'
CLASSIFIER = HERE/'baseline32k-small-grpo-task46-reward-classification-v1.py'
CLASSIFIER_SHA = '8c15bf32b3924caa1cd602060b3f1ba009f2ee35bfd8de4481b07005904b619a'
NATIVE_SHA = 'b730543748fd1b22b8286f7e5f8e5547cf3edaf8ee98fba19640c70eff2f8016'
CYCLE = 'baseline32k_small_TRAIN46_K6_20261011_v10'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path, *, maximum=1024*1024):
    path = Path(path)
    require(path.stat().st_size <= maximum, 'Bounded retained file required: '+str(path))
    return json.loads(path.read_text())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_builders():
    """Original record fields, with only honest unknown time and actual8 cap."""
    require(sha(EPISODE) == EPISODE_SHA, 'Original public episode changed')
    tree = ast.parse(EPISODE.read_text())
    segment = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'segments_from_calls')
    collect = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'collect_attempt')
    assignment = next(n for n in collect.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'record' for t in n.targets))
    original = copy.deepcopy(assignment)
    assignment = copy.deepcopy(assignment)
    positions = {key.value: i for i, key in enumerate(assignment.value.keys)}
    require(ast.unparse(assignment.value.values[positions['complete_episode_seconds']])
            == 'time.monotonic() - started', 'Original wall expression seam changed')
    assignment.value.values[positions['complete_episode_seconds']] = ast.Constant(None)
    limits = assignment.value.values[positions['diagnostic_limits']]
    step = next(i for i, key in enumerate(limits.keys) if key.value == 'max_steps')
    require(limits.values[step].value == 2, 'Original step cap metadata seam changed')
    limits.values[step] = ast.Constant(8)
    inverse = copy.deepcopy(assignment)
    inverse.value.values[positions['complete_episode_seconds']] = original.value.values[positions['complete_episode_seconds']]
    inverse.value.values[positions['diagnostic_limits']] = original.value.values[positions['diagnostic_limits']]
    require(ast.dump(inverse) == ast.dump(original), 'Complete original record source inverse required')
    namespace = dict(require=require, math=math, MODEL='gemma-4-E2B-it')
    exec(compile(ast.Module(body=[segment], type_ignores=[]), str(EPISODE)+':original-segments', 'exec'), namespace)
    record_code = compile(ast.fix_missing_locations(ast.Module(body=[assignment], type_ignores=[])),
                          str(EPISODE)+':retained-record-no-invented-time', 'exec')
    return namespace['segments_from_calls'], record_code


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def run(output):
    require(os.environ.get('BASELINE32K_TASK46_PREFIX_ROOT_ADMITTED') == '1'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46},
            'Only root CPU46 payload recovery is admitted')
    resource.setrlimit(resource.RLIMIT_AS, (2*1024**3, 2*1024**3))
    output = Path(output).resolve(); output.mkdir(exist_ok=False)
    began = time.monotonic(); deadline = began+55
    checked, inherited, bytes_read = {}, {}, 0
    try:
        require(sha(LEAF) == LEAF_SHA and sha(CLASSIFIER) == CLASSIFIER_SHA,
                'Frozen recovery/classification leaves changed')
        packet_path, parent_path = WORKER/'runtime-packet.json', WORKER/'full-cycle-parent.json'
        packet, parent = read_json(packet_path), read_json(parent_path)
        queue = read_json(WORKER.parent/'receipt.json')
        require(packet['cycle_id'] == parent['cycle_id'] == CYCLE and packet['task_id'] == 'requests_7309'
                and packet['seeds'] == list(range(731731, 731737)) and packet['learner_sequence_max'] == 32768,
                'Exact original admitted task46 identity/seeds/cap required')
        require(queue['reason'] == 'completed' and queue['exit_code'] == 1 and queue['timed_out'] is False
                and parent['status'] == 'failed' and parent['cleanup_errors'] == []
                and [p['phase'] for p in parent['phases']] == ['actor0_startup_activation']
                    +['collector'+str(i) for i in range(5)]
                and [p['exit_code'] for p in parent['phases'][1:]] == [0, 0, 0, 0, 1]
                and not (WORKER/'attempt5').exists() and not (WORKER/'update').exists(),
                'Closed paid prefix with no attempt5 or learner required')
        require(all(row.get('already_absent') is True or row.get('exit_code') == 0
                    for row in parent['owned_container_closures']), 'Old owned container cleanup incomplete')
        actor = packet['identity']
        require(any(row['pid'] == actor['actor_worker_pid'] for row in parent['stopped_owned_processes']),
                'Actual old actor PID must be in original owned cleanup')
        for row in parent['stopped_owned_processes']:
            stat = Path('/proc')/str(row['pid'])/'stat'
            if stat.exists():
                fields = stat.read_text().rsplit(')', 1)[1].split()
                require(fields[0] == 'Z' or int(fields[19]) != row['start_ticks'],
                        'Old original owned process remains live')
        native_path = GRADE/'native-verification.json'
        require(sha(native_path) == NATIVE_SHA, 'Earned actual native verification changed')
        native, result, proof = (read_json(GRADE/name) for name in
                                ('native-verification.json', 'result.json', 'candidate-error-proof.json'))
        verification = native['verification']
        require(result['passed'] is True and result['candidate_error_classified'] is True
                and result['native_verification_sha256'] == NATIVE_SHA
                and verification == proof['actual_native_verification'] == result['results']['candidate']
                and verification['resolved'] is False and verification['pytest_exit_code'] == 4
                and proof['training_reward'] == 0.0 and verification['failure_stage'] == 'pytest',
                'Actual unchanged original False/exit4/classification must be earned first')
        for path, digest in proof['direct_source_sha256'].items():
            require(sha(path) == digest, 'Actual candidate error proof source changed')

        def check_source(path, digest=None):
            nonlocal bytes_read
            require(time.monotonic() < deadline, 'Root55s payload recovery deadline')
            path = Path(path).resolve(); text = str(path)
            if text in checked:
                require(digest is None or checked[text] == digest, 'Conflicting actual source digest')
                return checked[text]
            if digest is not None and packet['source_sha256'].get(text) == digest:
                inherited[text] = digest
                return digest
            require(not path.is_relative_to(ROOT/'models') and path.suffix != '.safetensors'
                    and path.stat().st_size <= 64*1024**2, 'No model or unbounded payload source reads')
            bytes_read += path.stat().st_size
            require(bytes_read <= 512*1024**2, 'Root actual recovery source-read512MiB cap')
            actual = sha(path)
            require(digest is None or actual == digest, 'Actual retained source changed: '+text)
            checked[text] = actual
            return actual

        segments_from_calls, record_code = original_builders()
        core = load(HERE/'baseline32k-small-grpo-core-v1.py', '_root_CPU_actual_density_core').create(enabled=True)
        private = core.validate_group.func.__globals__['_private']()
        committed_source = HERE/'e2b_reboot_committed_sampler_resume_20261008.py'
        tree = ast.parse(committed_source.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_committed')
        namespace = dict(__file__=str(committed_source), require=require, hashlib=hashlib, Path=Path,
                         math=math, RUNNER=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py',
                         RUNNER_SHA='87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51',
                         MAX_DISCARDED_PREFILL_CALLS=32)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(committed_source)+':original-CPU-validator', 'exec'), namespace)
        validate_committed = namespace['validate_committed']
        rows = [read_json(WORKER/f'attempt{i}/e2b-episode.json', maximum=32*1024**2) for i in range(4)]
        directory = WORKER/'attempt4'
        calls_path, density_path, trajectory_path = (directory/name for name in
            ('training_calls.jsonl', 'density-calls.json', 'trajectory.json'))
        require(calls_path.stat().st_size <= 32*1024**2, 'Bounded actual calls required')
        calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
        require(len(calls) == 8, 'Eight original actual acting calls required')
        rollout_id = CYCLE+'-attempt4'
        segments, counts = segments_from_calls(calls, identity=actor, rollout_id=rollout_id)
        density = read_json(density_path, maximum=32*1024**2)
        trajectory = read_json(trajectory_path, maximum=32*1024**2)
        messages = trajectory.get('messages', [])
        require(any(message.get('extra', {}).get('actions') for message in messages)
                and any(message.get('role') == 'tool' for message in messages), 'Original actual tool attempt required')
        require(trajectory['info']['model_stats']['api_calls'] == len(calls)
                and messages[-1].get('role') == 'exit'
                and messages[-1].get('extra', {}).get('exit_status') == trajectory['info']['exit_status']
                and trajectory['info']['exit_status'] in
                    ('LimitsExceeded', 'Submitted', 'Terminated', 'TimeExceeded', 'RepeatedFormatError'),
                'Retained original trajectory must have a natural terminal state')
        resident_path = HERE/'e2b_public_episode_worker_v1.py'
        resident_node = next(n for n in ast.parse(resident_path.read_text()).body
                             if isinstance(n, ast.FunctionDef) and n.name == 'resident_matches')
        resident_scope = dict(require=require)
        exec(compile(ast.Module(body=[resident_node], type_ignores=[]), str(resident_path)+':original-resident-check', 'exec'), resident_scope)
        for i in range(2):
            gate = read_json(WORKER/f'attempt4-actor-gate{i}.json')
            results = json.loads(gate['response_utf8'])['results']
            require(len(results) == 1 and resident_scope['resident_matches'](results[0], actor),
                    'Original before/after actual resident actor witnesses required')
        reset_path, grader_path = output/'reset4.json', output/'grader4.json'
        reset = dict(schema='baseline32k_small_GRPO_retained_attempt_reset_recovery_v1',
                     environment_reset_id=str(directory), snapshot_sha256=actor['snapshot_sha256'],
                     base_commit='7407309c8a8a73aa2f4337184025d440bbedab7a',
                     original_published_HEAD=proof['canonical_reset_parent_HEAD'],
                     actual_bootstrap_baseline_HEAD=proof['actual_baseline_HEAD'],
                     reset_gate_passed_in_original_executed_source=True,
                     scope='Original source gated published reset before retained actor capture; '
                           'no new reset or actor work. Bootstrap source equality is earned by exact native candidate proof.')
        write(reset_path, reset); write(grader_path, verification)
        links = {}
        direct_paths = (EPISODE, LEAF, CLASSIFIER, Path(__file__).resolve(), packet_path, parent_path,
                        WORKER.parent/'receipt.json', calls_path, density_path, trajectory_path,
                        directory/'agent.patch', directory/'verification_pytest.log',
                        directory/'Docker-image-alias-gate.json', reset_path, grader_path,
                        native_path, GRADE/'result.json', GRADE/'candidate-error-proof.json',
                        WORKER/'attempt4-actor-gate0.json', WORKER/'attempt4-actor-gate1.json')
        for path in direct_paths:
            links[str(path)] = check_source(path)
        for path, digest in proof['direct_source_sha256'].items():
            require(path not in links or links[path] == digest, 'Conflicting actual classification source')
            links[path] = check_source(path, digest)
        snapshot = ROOT/'data/snapshots/requests_7309.tgz'
        links[str(snapshot)] = check_source(snapshot, actor['snapshot_sha256'])
        for path in (ROOT/'benchmarks/run_one.py', HERE/'baseline32k-small-grpo-task46-binder-v1.py',
                     HERE/'e2b_next_TRAIN31_episode_resume_20261009_v1.py', resident_path,
                     HERE/'e2b_eight_step_collector_v2_resume_20261008.py', committed_source,
                     ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json'):
            digest = packet['source_sha256'].get(str(path))
            require(digest is not None, 'Original admitted source absent: '+str(path))
            links[str(path)] = check_source(path, digest)
        for call in density:
            for path, digest in call['direct_source_sha256'].items():
                require(path not in links or links[path] == digest, 'Conflicting original capture source')
                links[path] = check_source(path, digest)
        runner = load(ROOT/'benchmarks/run_one.py', '_source_only_native_reward_label')
        namespace = dict(task_id='requests_7309', rollout_id=rollout_id, cycle_id=CYCLE,
                         attempt_index=4, seed=packet['seeds'][4], identity=actor, MODEL='gemma-4-E2B-it',
                         run_dir=directory, tool_attempt=True, verification=verification,
                         segments=segments, counts=counts, density=density, links=links, runner=runner,
                         episode={'native_runner_return': None, 'retained_trajectory': str(trajectory_path),
                                  'scope': 'Original runner return was not durably saved; actual trajectory terminal is separately validated.'})
        exec(record_code, namespace)
        recovered = namespace['record']
        recovered['recovery'] = dict(original_guard_failure_retained=True, original_trajectory_identity_preserved=True,
                                     actual_native_verification_ref=str(native_path),
                                     actual_native_candidate_error_proof=str(GRADE/'candidate-error-proof.json'),
                                     original_complete_episode_seconds=None, actor_rerun=False,
                                     scope='Original paid attempt4 actions/currentq/old actor PID remain unchanged. '
                                           'Native failed-solution reward earned separately; original full episode time unknown.')
        rows.append(recovered)
        total_calls, row_refs, required_sources = 0, [], dict(links)
        epoch = load(LEAF, '_root_actual_task46_epoch').module()
        manifest = dict(schema='baseline32k_small_GRPO_task46_actual_prefix04_epoch_resume_v1',
                        status='ACTUAL_TASK46_PREFIX04_RETAINED_NATIVE_CLASSIFICATION_QUALIFIED',
                        created_utc=datetime.now(timezone.utc).isoformat(), task_number=46, task_id='requests_7309',
                        logical_cycle_id=CYCLE, completed_indices=list(range(5)), pending_indices=[5],
                        seeds=packet['seeds'], common_policy=epoch.policy(actor), actual_old_actor_identity=actor)
        for i, row in enumerate(rows):
            require(row['actor_identity'] == actor and row['attempt_index'] == i
                    and row['seed'] == packet['seeds'][i] and row['cycle_id'] == CYCLE
                    and row['task_id'] == 'requests_7309' and row['reset_observed'] is True
                    and row['tool_attempt'] is True and row['reward'] == 0.0
                    and row['verification']['resolved'] is False
                    and row['verification']['pytest_exit_code'] == (4 if i == 4 else 1),
                    'Exact original paid index/identity/tool/native reward required')
            require(len(row['density_calls']) == len(row['segments']) == len(row['request_token_counts']) == 8,
                    'Every original eight-call witness must be retained')
            for segment, count, witness in zip(row['segments'], row['request_token_counts'], row['density_calls']):
                prompt = count['input_tokens']
                require(segment['action_mask'] == [False]*prompt+[True]*count['output_tokens']
                        and len(segment['input_ids']) == prompt+count['output_tokens'] <= 32768,
                        'Original prompt/action mask and combined cap required')
                validate_committed(witness)
                core.validate_observed_density(witness=witness, prompt_ids=segment['input_ids'][:prompt],
                    returned_ids=segment['input_ids'][prompt:], old_logprobs=segment['old_logprobs'][prompt:],
                    finish_reason=witness['finish_reason'], stop_reason=witness.get('stop_reason'),
                    seed=witness['request_seed'], identity=actor, request_id=witness['engine_request_id'])
                private.verify_density_source(witness, row['direct_source_sha256'])
                total_calls += 1
            for path, digest in row['direct_source_sha256'].items():
                check_source(path, digest)
            if i == 4:
                row_path = output/'record4.json'; write(row_path, row)
            else:
                row_path = WORKER/f'attempt{i}/e2b-episode.json'
            digest = check_source(row_path)
            row_refs.append(dict(path=str(row_path), sha256=digest)); required_sources[str(row_path)] = digest
        require(not any(name.split('.')[0] in ('torch', 'vllm', 'transformers', 'numpy') for name in sys.modules),
                'Actual CPU recovery imported a forbidden framework')
        manifest.update(records=row_refs, required_source_sha256=required_sources,
                        old_epoch_closed_owned_cleanup_verified=True, learner_updates_dispatched_in_old_job=0,
                        original_failed_parent_seconds=parent['complete_parent_wall_seconds'],
                        native_regrade_seconds=result['seconds'], original_attempt4_complete_episode_seconds=None,
                        CPU_actual_density_calls_checked=total_calls,
                        committed_sampler_and_original_actual_epoch_density_checks_passed=True,
                        actor_rollouts_repeated=0, records_relabelled=False, complete_group_validated=False,
                        qualification_scope='Prefix transport/reset/native failed-solution reward/density only. '
                                            'K6 and numerical/training/full-cycle qualification remain unknown/false.',
                        inherited_original_source_sha256=inherited, source_payload_join='Unchanged root-admitted10 source pins reused; '
                            'new retained dynamic sources hashed; no model/adapter/immutable full-registry rescan.',
                        dispatch_admitted=False, default_off=True, CPU_affinity=[46], GPU_Docker_framework_calls=0,
                        preparation_seconds=time.monotonic()-began, new_source_bytes_hashed=bytes_read)
        require(total_calls == 40 and time.monotonic() < deadline, 'Complete bounded prefix40 actual calls required')
        manifest_path = output/'prefix.json'; write(manifest_path, manifest)
        receipt = dict(passed=True, prefix_ref=dict(path=str(manifest_path), sha256=sha(manifest_path)),
                       record4_ref=row_refs[4], actual_old_actor_worker_PID=actor['actor_worker_pid'],
                       retained_indices=list(range(5)), pending_new_indices=[5], rewards=[row['reward'] for row in rows],
                       native_attempt4_pytest_exit_code=4, actual_density_calls_checked=total_calls,
                       actor_rollouts_repeated=0, learner_updates=0, GPU_Docker_framework_calls=0,
                       complete_group_validated=False, qualified_complete_cycle=False,
                       new_source_bytes_hashed=bytes_read, inherited_source_pin_count=len(inherited),
                       seconds=time.monotonic()-began, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       root_dispatch_authority=False, original_record_fields_source_inverse_verified=True)
        write(output/'result.json', receipt)
        print(json.dumps(receipt))
    except BaseException as error:
        write(output/'failure.json', dict(passed=False, error=type(error).__name__+': '+str(error),
                                         seconds=time.monotonic()-began, source_bytes_hashed=bytes_read,
                                         actor_rollouts_repeated=0, GPU_Docker_framework_calls=0,
                                         dispatch_admitted=False))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--output', type=Path)
    options = parser.parse_args()
    if options.run:
        require(options.output is not None, 'New retained output directory required')
        run(options.output)
    else:
        print('{"default_off":true,"payload_reads":0,"GPU_Docker_framework_calls":0,"dispatch_admitted":false}')
