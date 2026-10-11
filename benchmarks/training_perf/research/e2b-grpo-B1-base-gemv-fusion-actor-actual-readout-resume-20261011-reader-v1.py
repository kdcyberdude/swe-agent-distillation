"""Default-off JSON-only qualification of the retained actual B1 operand report."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import time

ROOT = Path(__file__).resolve().parents[3]
H = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'e2b-grpo-B1-base-gemv-fusion-actor-actual-readout-resume-20261011-'
AUTHOR = 'e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-'
LABEL = 'e2b_grpo_B1_base_epilogue_actual_graph1_actor_resume_20261011_gpu0_v1'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
BINDING_SHA = '4884c1fb8e0e88e2188942d06def5445c24b4ffcecbd032b274ced49612a6163'
RUNTIME_SHA = 'aa6985403b47f1f35c10996aaeaf749fe1f2676f72c855e8a4091cbb06be1e18'
PREP_SHA = '5c3a71022d6c6015676e4ed3864a5a22fb1f39a08b0827f3ab3d11b91563f6fe'
GRAPH_SHA = '450fbeee244f857d080867def295cb972f834cc30b6d17e263fbda5b48d91bcc'
OUT = H / (PREFIX + 'prerequisite-v1.json')
CASE_COUNTS = {'sliding_qkv': 12, 'full_qkv': 3, 'shared_sliding_q': 16,
               'shared_full_q': 4, 'shared_gate_up_base_only': 20, 'shared_down_base_only': 20}


def require(value, message):
    if not value:
        raise ValueError(message)


def identity(s):
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


class Reads:
    def __init__(self):
        self.values = {}; self.pins = {}; self.bytes = 0

    def read(self, path, expected=None):
        path = Path(path)
        require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
                and path.suffix in ('.json', '.py'), 'Canonical named JSON/source only')
        require(path.is_relative_to(JOB) or path.is_relative_to(H), 'Only named retained metadata and source')
        key = str(path)
        if key in self.values:
            require(expected is None or self.pins[key]['sha256'] == expected, 'Cached pin differs')
            return self.values[key]
        before = path.stat()
        require(0 < before.st_size <= 2 * 2**20 and self.bytes + before.st_size <= 32 * 2**20,
                'Declared single/aggregate metadata caps before open')
        with path.open('rb') as stream:
            fd_before = os.fstat(stream.fileno()); raw = stream.read(before.st_size + 1)
            fd_after = os.fstat(stream.fileno())
        require(identity(before) == identity(fd_before) == identity(fd_after) == identity(path.stat())
                and len(raw) == before.st_size, 'Stable FD/path content identity; atime excluded')
        digest = hashlib.sha256(raw).hexdigest()
        require(expected is None or digest == expected, 'Exact retained content pin')
        self.bytes += len(raw)
        self.pins[key] = dict(path=key, bytes=len(raw), sha256=digest, stat=identity(before))
        value = json.loads(raw) if path.suffix == '.json' else raw.decode()
        self.values[key] = value
        return value

    def pinned(self, ref):
        require(isinstance(ref, dict) and set(('path','bytes','sha256')) <= set(ref), 'Complete reference')
        value = self.read(ref['path'], ref['sha256'])
        require(self.pins[ref['path']]['bytes'] == ref['bytes'], 'Exact reference byte size')
        return value


def rpc(row):
    require(row['HTTP_status'] == 200, 'Successful local recorded RPC')
    response = json.loads(row['response_utf8'])
    require(isinstance(response['results'], list) and len(response['results']) == 1, 'One original TP1 worker result')
    return response['results'][0]


def validate_reports(numerical):
    require(numerical['passed'] is True and numerical['native_and_candidate_same_operands'] is True
            and numerical['FP32_reference_TF32'] is False and numerical['bound_declared_before_arrays'] is True
            and numerical['diagnostic_observer_overhead'] is True, 'Original declared represented-input reference')
    require(all(numerical[k] is False for k in ('actor_performance_qualified','sampler_quality_qualified','whole_cycle_qualified')),
            'No broader promotion by primitive report')
    rows = numerical['reports']
    expected = {f'language_model.model.layers.{i}.self_attn.' + ('qkv_proj' if i < 15 else 'q_proj') for i in range(35)}
    expected |= {f'language_model.model.layers.{i}.mlp.{name}' for i in range(15,35) for name in ('gate_up_proj','down_proj')}
    require(len(rows) == 75 and {r['projection'] for r in rows} == expected
            and Counter(r['case'] for r in rows) == CASE_COUNTS, 'Exact affected 35 attention + 40 shared MLP projections')
    for row in rows:
        index = int(re.search(r'\.layers\.(\d+)\.', row['projection']).group(1))
        case = ('shared_gate_up_base_only' if row['projection'].endswith('.gate_up_proj') else
                'shared_down_base_only' if row['projection'].endswith('.down_proj') else
                ('shared_' if index >= 15 else '') + ('full_q' if index >= 15 else 'full_qkv') if index % 5 == 4 else
                ('shared_sliding_q' if index >= 15 else 'sliding_qkv'))
        require(row['case'] == case, 'Case aligns exact current layer projection')
        require(type(row['GPU_replay_ordinal_delta']) is int and row['GPU_replay_ordinal_delta'] == 336
                and row['represented_operands_copied_inside_actual_graph'] is True, 'Post-request graph operands, not capture dummy')
        require(type(row['exact_pair_unequal']) is int and row['exact_pair_unequal'] >= 0, 'Exact differences remain diagnostics')
        require(set(row['errors']) == {'native','candidate'}, 'Both affected operations independently reported')
        for errors in row['errors'].values():
            values = [errors['max_abs'], errors['rms_abs'], errors['max_bound_ratio'], *errors['bound_ratio_p50_p95_p99']]
            require(all(type(x) in (int,float) and math.isfinite(x) and x >= 0 for x in values), 'All reported errors finite/nonnegative')
            q = errors['bound_ratio_p50_p95_p99']
            require(len(q) == 3 and q == sorted(q) and q[-1] <= errors['max_bound_ratio'] <= 1
                    and errors['rms_abs'] <= errors['max_abs'] and type(errors['outliers']) is int and errors['outliers'] == 0,
                    'Every predeclared condition ratio <=1, zero outliers and consistent distributions')
    return {arm: dict(max_bound_ratio=max(r['errors'][arm]['max_bound_ratio'] for r in rows),
                     max_absolute_error=max(r['errors'][arm]['max_abs'] for r in rows), outliers=0)
            for arm in ('native','candidate')}


def helpers(reads):
    graph = H / 'e2b_decode_graph_actor_worker_v2_resume_20261008.py'
    source = reads.read(graph, '1cc21b65a54937206808e14c8fb36e93b5f882248c3e20ae04bb00d8a8111792')
    reads.read(H / 'e2b_decode_graph_actor_runtime_v2_resume_20261008.py', GRAPH_SHA)
    reads.read(H / 'e2b_cycle_runtime_witness_v1.py')
    binding_source = reads.read(H / (AUTHOR+'worker-v1.py'), 'a21863e3cf90b81e71bcdf32ef6170cee26c140474bf94409cc636229a079f7c')
    reads.read(H / (AUTHOR+'runtime-v1.py'), RUNTIME_SHA)
    reads.read(H / (AUTHOR+'binding-v1.py'), BINDING_SHA)
    namespace = dict(require=require, ast=ast, HERE=H, sha=lambda p: reads.pins[str(p)]['sha256'],
                     hashlib=hashlib, RUNTIME=H / (AUTHOR+'runtime-v1.py'), _binding_sha=BINDING_SHA,
                     __file__=str(graph))
    for code,names in ((source,('check_head','check_observation')), (binding_source,('check_binding',))):
        nodes = [n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name in names]
        require({n.name for n in nodes} == set(names), 'Exact actual source validator functions')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(graph)+':actual_scalar_validators','exec'),namespace)
    return namespace


def run(reads):
    receipt = reads.read(JOB/'receipt.json')
    require(receipt['label'] == LABEL and receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt['timed_out'] is False and receipt['gpus'] == [0], 'Exact successful completed diagnostic C0')
    pair = reads.read(JOB/'worker/private-expand-actor-pair.json')
    require(pair['schema'] == 'e2b_B1_base_epilogue_actor_pair_runtime_v1'
            and pair['status'] == 'NATIVE_PRIVATE_GRAPH1_ACTOR_SCREEN_RETAINED'
            and all(pair[k] is False for k in ('performance_qualified','quality_qualified','whole_cycle_qualified','genuine_learner','automatic_promotion')),
            'Retained diagnostic scope')
    plan = reads.read(JOB/'worker/executed-pair-plan.json', pair['plan']['sha256'])
    require(plan['schema'] == 'e2b_B1_base_epilogue_actor_pair_plan_v1' and plan['fusion_phase'] == 'represented_operands'
            and plan['fusion_numerical_prerequisite'] is None and plan['arms'] == ['native','candidate']
            and plan['gpus'] == [0] and plan['UUID'] == UUID, 'Exact admitted operand capture plan')
    prep = reads.pinned(plan['source_preparation']); require(plan['source_preparation']['sha256'] == PREP_SHA, 'Exact frozen actor PREP')
    require(len(prep['source_sha256']) == 154 and plan['source_sha256'] == {**prep['source_sha256'], str(H/(AUTHOR+'preparation-v1.json')):PREP_SHA},
            'Exact original 154 + PREP source registry, no payload rehash')
    packet = reads.pinned(plan['original_eight_request_packet']); authority = reads.pinned(plan['current_root_authority'])
    original_identity = prep['original_contract']['identity']
    require(packet['identity'] == original_identity and authority['checkpoint_identity'] == packet['checkpoint_identity']
            and authority['full_checkpoint_sha256'] == original_identity['base_checkpoint_sha256']
            and authority['actor_packet'] == plan['original_eight_request_packet']
            and authority['source_preparation'] == plan['source_preparation']
            and authority['boot_id'] == pair['current_boot_id']
            and all(authority[k] is True for k in ('root_authorized_once','source_review_passed','current_checkpoint_and_adapter_authority_complete',
                                                  'current_GPU0_lease_and_owner_admission_complete','original_model_header_preflight_retained')),
            'Earned root model/adapter/source/boot authority; no fresh model/header read')
    require(reads.pinned(plan['fusion_operation_readout'])['passed'] is True, 'Affected synthetic operation prerequisite')
    functions = helpers(reads); summaries = {}; bodies = []; prompts = []; numerical = None
    require(all(plan['source_sha256'].get(path)==ref['sha256'] for path,ref in reads.pins.items() if path.endswith('.py')),
            'Actual scalar validator/source providers match admitted registry')
    for arm,link in zip(('native','candidate'),pair['arms']):
        require(link['arm'] == arm and link['exit_code'] == 0 and Path(link['result_path']) == JOB/f'worker/{arm}/decode-graph-actor.json', 'Exact pair arm/result path')
        record = reads.read(link['result_path'],link['result_sha256']); row = record['arms'][0]
        require(record['graph_arm'] == 'graph' and record['UUID'] == UUID and record['physical_GPU'] == 0
                and record['boot_id'] == pair['current_boot_id'] and record['optimizer_updates'] == 0
                and record['learner_launched'] is False and record['real_episode_or_grader_launched'] is False
                and record['entry_sha256'] == prep['source_sha256'][str(H/(AUTHOR+'worker-v1.py'))], 'Actual original graph1 source/request scope')
        sampler = rpc(reads.read(JOB/f'worker/{arm}/original.sampler.json',row['sampler_sha256']))
        head = rpc(reads.read(JOB/f'worker/{arm}/realized-head.json')); resident = rpc(reads.read(JOB/f'worker/{arm}/resident-adapter.json'))
        functions['check_head'](head,'graph'); functions['check_observation'](sampler,'graph')
        functions['check_binding'](head['private_expand_binding'],arm,True)
        functions['check_binding'](sampler['private_expand_binding'],arm,True)
        require(head['private_expand_binding'] == sampler['private_expand_binding']
                and head['worker_pid'] == sampler['worker_pid'] == resident['worker_pid']
                and resident['adapter_sha256'] == original_identity['adapter_sha256'] and resident['adapter_id'] == 1
                and resident['adapter_projection_count'] == 50 and resident['actual_adapter_bytes_loaded'] is True
                and resident['actual_nonzero_B_bytes_loaded'] is True and resident['unused_slices_and_padding_zero'] is True,
                'Actual same worker loaded nonzero adapter and persistent current-B binding')
        http = reads.read(JOB/f'worker/{arm}/original.http.json'); require(http['HTTP_status'] == 200, 'Recorded original HTTP success')
        body = json.loads(http['request_utf8']); response = json.loads(http['response_utf8']); choice = response['choices'][0]
        tokenized = json.loads(reads.read(JOB/f'worker/{arm}/tokenize.json')['response_utf8'])
        require(body['model'] == original_identity['actor_alias'] and body['seed'] == 731731 and body['max_tokens'] == 512
                and body['temperature'] == body['top_p'] == 1 and body['top_k'] == 0
                and response['prompt_token_ids'] == tokenized['tokens'] and tokenized['count'] == 1302,
                'Original prompt, seed, native neutral sampler and tokenization')
        normalized = {k:v for k,v in body.items() if k!='request_id'}; bodies.append(normalized); prompts.append(tokenized['tokens'])
        steps = sampler['steps']; count = row['completion_tokens']; require(0<count<=512 and len(steps)==count==len(choice['token_ids'])==sampler['all_sampled_calls_recorded'], 'Every actual committed action retained')
        require(sampler['all_passed'] is True and response['id'] == sampler['engine_request_id'] == 'chatcmpl-'+body['request_id']
                and re.fullmatch(re.escape(sampler['engine_request_id'])+r'-[0-9a-f]{8}',sampler['internal_engine_request_id'])
                and sampler['committed_observer_sha256']==sampler['observer_source_sha256']
                and sampler['observer_source_sha256'] in prep['source_sha256'].values(), 'External/internal native request identity/source')
        prompt_sha = hashlib.sha256(json.dumps(tokenized['tokens'],separators=(',',':')).encode()).hexdigest()
        for i,(step,token) in enumerate(zip(steps,choice['token_ids'])):
            require(step['passed'] is True and step['sampled_token_id'] == token and step['action_index'] == i
                    and step['sampler_call_index'] == i and step['engine_request_id'] == sampler['internal_engine_request_id']
                    and step['external_engine_request_id'] == response['id'] and step['actual_sampling_seed'] == body['seed']
                    and step['prompt_ids_sha256'] == prompt_sha and step['lora_alias'] == body['model'] and step['lora_id'] == 1
                    and step['commit_observation']['discard'] is False
                    and step['commit_observation']['request_id']==sampler['internal_engine_request_id']
                    and step['commit_observation']['worker_pid']==sampler['worker_pid']
                    and step['commit_observation']['source_sha256']==plan['source_sha256'][step['commit_observation']['source']]
                    and step['requested_and_effective_neutral'] is True and step['full_vocab_logits_byte_equal'] is True
                    and step['raw_FP32_logits_sha256'] == step['actual_TopKTopP_input_sha256']
                    and type(step['raw_model_logprob']) in (int,float) and math.isfinite(step['raw_model_logprob']) and step['raw_model_logprob'] <= 0,
                    'Request-indexed q/RNG/neutral-transform/committed-action joins')
        terminal = reads.read(row['terminal_path'],row['terminal_sha256'])
        require(Path(row['terminal_path']).parent == JOB/f'worker/{arm}/engine-terminals'
                and terminal['finished'] is True and terminal['finish_reason'] == 'stop' and terminal['stop_reason'] == 50
                and terminal['request_id'] == response['id'] and terminal['prompt_token_ids'] == tokenized['tokens']
                and terminal['token_ids'] == choice['token_ids'] and terminal['API_server_pid'] == record['actor_PID']
                and terminal['serving_source_sha256'] in prep['source_sha256'].values()
                and terminal['observer_source_sha256'] in prep['source_sha256'].values(), 'Natural native terminal; HTTP tool_calls is not engine finish')
        stopped = record['stopped_owned_processes']; owners = record['final_snapshot']['gpus']['0']['owners']
        require(any(x['pid']==record['actor_PID'] and x['start_ticks']==record['actor_start_identity']['start_ticks'] for x in stopped)
                and any(x['pid']==sampler['worker_pid'] for x in stopped) and all(x['type']=='G' for x in owners)
                and not record['final_snapshot']['active_lab_jobs'], 'Recorded owned actor/rank cleanup and no retained compute owner')
        require(type(row['request_wall_seconds']) in (int,float) and math.isfinite(row['request_wall_seconds']) and row['request_wall_seconds']>0, 'Finite request timing diagnostic')
        summaries[arm] = dict(completion_tokens=count,request_wall_seconds=row['request_wall_seconds'],actual_replays=sampler['decode_graph_observation']['actual_replay_calls'],cleanup_recorded=True)
        if arm=='candidate': numerical=sampler['fusion_actual_operand_numerical']
    require(bodies[0]==bodies[1] and prompts[0]==prompts[1], 'Same original request body except fresh ID; actual completions may differ')
    summary = validate_reports(numerical)
    return dict(schema='e2b_B1_actual_actor_represented_operand_reviewed_prerequisite_v1',passed=True,
                binding_sha256=BINDING_SHA,original_identity=original_identity,actual_post_request_GPU_replay_operands=True,
                native_candidate_FP32_conditioning_passed=True,projection_count=75,GPU_replay_ordinal_delta=336,
                numerical_summary=summary,exact_pair_unequal_coordinates=sum(r['exact_pair_unequal'] for r in numerical['reports']),
                numerical_scope='Producer GPU-computed predeclared bounds independently checked as JSON scalars; last copied operand per affected projection, not every token/operand',
                arms=summaries,diagnostic_observer_overhead=True,comparable_gain=False,performance_qualified=False,
                quality_qualified=False,whole_cycle_qualified=False,genuine_learner=False,automatic_promotion=False,
                future_unprofiled_pair_prerequisite_fields_supported=True,fresh_root_unprofiled_dispatch_still_required=True,
                raw_tensor_model_header_DSO_trace_archive_GPU_framework_bytes=0,evidence=reads.pins,logical_metadata_source_bytes=reads.bytes)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--read',action='store_true')
    args=parser.parse_args()
    if not args.read:
        print(json.dumps(dict(default_off=True,actual_reads=0))); return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0)=={45}, 'Declared CPU45/no CUDA view')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')), 'One math thread')
    require(not OUT.exists(), 'Create-only retained prerequisite')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30)); began=time.monotonic(); reads=Reads(); result=run(reads)
    result['resources']=dict(wall_seconds=time.monotonic()-began,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,CPU=45)
    with OUT.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=True,output=str(OUT),bytes=OUT.stat().st_size,logical_bytes=reads.bytes)))


if __name__=='__main__': main()
