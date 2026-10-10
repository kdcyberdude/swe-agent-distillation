"""CPU-only closure of retained compact actor evidence; no actor/framework calls."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
from datetime import datetime, timezone

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
J = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_grpo_private_registered_expand_graph1_actor_resume_20261011_gpu0_v1'
PREFIX = 'e2b-grpo-private-expand-actor-closed-readout-resume-20261011-'
CAP = 32 * 2**20
records, cache = {}, {}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def raw(path):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink(), 'Canonical declared metadata/source')
    if str(path) not in cache:
        size = path.stat().st_size
        require(size <= 2 * 2**20 and sum(r['bytes'] for r in records.values()) + size <= CAP, 'Read budget before bytes')
        data = path.read_bytes()
        require(len(data) == size, 'Stable metadata size')
        cache[str(path)] = data
        records[str(path)] = dict(path=str(path), bytes=size, sha256=hashlib.sha256(data).hexdigest())
    return cache[str(path)]

def read(path): return json.loads(raw(path))
def sha(path): return records[str(Path(path))]['sha256'] if str(Path(path)) in records else hashlib.sha256(raw(path)).hexdigest()

class SourcePath(type(Path())):
    def read_bytes(self): return raw(self)
    def read_text(self, encoding=None, errors=None): return raw(self).decode(encoding or 'utf-8', errors or 'strict')

def function(path, name, namespace):
    text = raw(path).decode()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.get_source_segment(text, node), str(path) + ':exact-retained-callable', 'exec'), namespace)
    return namespace[name]

def main():
    started = time.perf_counter()
    require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU44/empty CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')), 'Math1')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    pair = read(J / 'worker/private-expand-actor-pair.json')
    receipt, launch, job = (read(J / p) for p in ('receipt.json','launch.json','job.json'))
    plan = read(pair['plan']['path'])
    require(records[pair['plan']['path']] == pair['plan'], 'Exact current pair plan pin')
    require(receipt['exit_code'] == 0 and receipt['timed_out'] is False and receipt['reason'] == 'completed'
            and receipt['command'] == launch['command'] and launch['job_sha256'] == sha(J / 'job.json'), 'Actual queue C0/launch/job join')
    authority = read(plan['current_root_authority']['path'])
    require(records[plan['current_root_authority']['path']] == plan['current_root_authority'], 'Exact root authority pin')
    require(pair['status'] == 'NATIVE_PRIVATE_GRAPH1_ACTOR_SCREEN_RETAINED'
            and [a['arm'] for a in pair['arms']] == ['native','candidate']
            and pair['current_boot_id'] == launch['boot_id'] == authority['boot_id'], 'Bound pair/current boot')
    source_map = plan['source_sha256']
    source_names = ['e2b_chat_capture_v1.py', 'e2b_reboot_committed_sampler_resume_20261008.py',
                    'e2b_batched_sampler_observer_resume_20261008.py', 'e2b_decode_graph_actor_worker_v2_resume_20261008.py',
                    'e2b_cycle_runtime_witness_v1.py', 'e2b_decode_graph_actor_runtime_v2_resume_20261008.py',
                    'e2b_observer_actor_screen_v2_resume_20261008.py', 'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py',
                    'e2b-grpo-private-expand-actor-resume-20261011-runtime-v1.py']
    for name in source_names:
        path = H / name
        require(source_map[str(path)] == sha(path), 'Selected current source pin ' + name)
    ns = dict(require=require, ast=ast, math=math, hashlib=hashlib, Path=SourcePath, HERE=SourcePath(H), sha=sha,
              __file__=str(H / 'e2b_decode_graph_actor_worker_v2_resume_20261008.py'))
    parse_chat = function(H / 'e2b_chat_capture_v1.py', 'parse_chat', dict(ns))
    check_head = function(H / 'e2b_decode_graph_actor_worker_v2_resume_20261008.py', 'check_head', dict(ns))
    check_observation = function(H / 'e2b_decode_graph_actor_worker_v2_resume_20261008.py', 'check_observation', dict(ns))
    check_binding = function(H / 'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py', 'check_binding',
                             dict(ns, RUNTIME=SourcePath(H / 'e2b-grpo-private-expand-actor-resume-20261011-runtime-v1.py')))
    committed_path = H / 'e2b_reboot_committed_sampler_resume_20261008.py'
    constants = {}
    for node in ast.parse(raw(committed_path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('RUNNER_SHA','MAX_DISCARDED_PREFILL_CALLS'):
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    runner = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
    require(source_map[str(runner)] == constants['RUNNER_SHA'], 'Committed native runner pin in actual source map')
    validate = function(committed_path, 'validate_committed', dict(ns, **constants, RUNNER=runner,
                        __file__=str(H / 'e2b_batched_sampler_observer_resume_20261008.py')))
    summaries, arrays, bodies, prompts = {}, {}, {}, {}
    retained = []
    for item in pair['arms']:
        arm = item['arm']; A = J / 'worker' / arm
        result = read(item['result_path'])
        require(item['exit_code'] == 0 and sha(item['result_path']) == item['result_sha256'], 'Pair arm result SHA/exit')
        executed = read(A / 'executed-plan.json')
        expected = dict(plan, schema='e2b_decode_graph_actor_plan_v1', private_expand_schema='e2b_private_registered_expand_arm_v1',
                        graph_arm='graph', expand_arm=arm, arms=['original'], current_root_boot_id=pair['current_boot_id'])
        require(executed == expected and result['plan_sha256'] == sha(A / 'executed-plan.json')
                and result['entry_sha256'] == sha(H / source_names[-2]), 'Exact arm plan/body source')
        require(result['UUID'] == launch['uuids'][0] == plan['UUID'] and result['physical_GPU'] == 0
                and result['boot_id'] == pair['current_boot_id'] and result['sampling_arithmetic_changed'] is (arm == 'candidate'), 'Actual device/boot/arithmetic scope')
        row = result['arms'][0]
        http = read(A / 'original.http.json'); body, response = (json.loads(http[k]) for k in ('request_utf8','response_utf8'))
        sampler = read(row['sampler_path']); witness = json.loads(sampler['response_utf8'])['results'][0]
        terminal = read(row['terminal_path'])
        head_record = read(A / 'realized-head.json'); head = json.loads(head_record['response_utf8'])['results'][0]
        tokenized = read(A / 'tokenize.json'); prompt = json.loads(tokenized['response_utf8'])['tokens']
        require(all(x['HTTP_status'] == 200 for x in (http,sampler,head_record,tokenized)), 'Actual request/control RPC successes')
        require(sha(row['sampler_path']) == row['sampler_sha256'] and sha(row['terminal_path']) == row['terminal_sha256'], 'Witness/terminal source joins')
        p, tokens, scores = parse_chat(body, response, terminal)
        validate(witness); graph = check_observation(witness, 'graph'); check_head(head, 'graph')
        check_binding(head['private_expand_binding'], arm)
        check_binding(witness['private_expand_binding'], arm, require_eligible=arm == 'candidate')
        require(p == prompt and tokens == row['token_ids'] and scores == row['raw_q']
                and row['completion_tokens'] == len(tokens) == len(witness['steps'])
                and [s['sampled_token_id'] for s in witness['steps']] == tokens
                and [s['raw_model_logprob'] for s in witness['steps']] == scores, 'Actual HTTP/prompt/native sampler/committed token/q equality')
        require(witness['all_passed'] is True and all(s['requested_and_effective_neutral'] is True
                and s['full_vocab_logits_byte_equal'] is True and s['raw_FP32_logits_sha256'] == s['actual_TopKTopP_input_sha256']
                and s['actual_sampling_seed'] == 731731 and s['lora_id'] == 1 for s in witness['steps']), 'Original neutral sampling/q metadata')
        require(terminal['API_server_pid'] == result['actor_PID'] and head['worker_pid'] == witness['worker_pid'], 'Actual server/worker identity join')
        require(http['request_wall_seconds'] == row['request_wall_seconds'] > 0 and all(result[k] is False for k in
                ('learner_launched','real_episode_or_grader_launched','performance_qualified','whole_cycle_qualified','quality_qualified','automatic_promotion'))
                and result['optimizer_updates'] == 0, 'Clock and qualification scope')
        stopped = {r['pid'] for r in result['stopped_owned_processes']}
        require({result['actor_PID'], witness['worker_pid']} <= stopped and not result['final_snapshot']['active_lab_jobs']
                and result['final_snapshot']['gpus']['0']['owners'] == result['baseline_snapshot']['gpus']['0']['owners'], 'Recorded owned cleanup and final owner restoration')
        log = raw(A / 'actor.log').decode().splitlines()
        errors = [i for i,l in enumerate(log,1) if 'ERROR' in l or 'Traceback (most recent call last)' in l]
        shutdown = next(i for i,l in enumerate(log,1) if '[shutdown]' in l and 'signal=SIGTERM' in l)
        require(not errors or min(errors) > shutdown, 'No local error before explicit shutdown')
        http_ok = [i for i,l in enumerate(log,1) if 'chat/completions HTTP/1.1" 200' in l]
        rpc_ok = [i for i,l in enumerate(log,1) if 'collective_rpc HTTP/1.1" 200' in l]
        require(http_ok and rpc_ok and max(http_ok) < max(rpc_ok) < shutdown, 'Request then witness RPC then shutdown chronology')
        duration = row['request_wall_seconds']
        summaries[arm] = dict(completion_tokens=len(tokens), prompt_tokens=len(p), request_wall_seconds=duration,
            descriptive_generated_tokens_per_second=len(tokens)/duration, startup_seconds=result['startup_seconds'],
            worker_wall_seconds=result['worker_wall_seconds'], sampled_peak_resources=result['peak_resources'], graph=graph,
            binding_at_startup=head['private_expand_binding'], binding_at_final_witness=witness['private_expand_binding'],
            terminal_finish_reason=terminal['finish_reason'], HTTP_finish_reason=response['choices'][0]['finish_reason'],
            cleanup=dict(stopped_owned_PIDs=sorted(stopped), final_owners_restored=True, explicit_SIGTERM_line=shutdown,
                         first_error_line=min(errors) if errors else None, classification='owned_shutdown_after_successful_request_and_witness_RPC'))
        arrays[arm] = dict(token_ids=tokens, raw_q=scores)
        bodies[arm] = {k:v for k,v in body.items() if k != 'request_id'}; prompts[arm] = p
        retained.append((body,response,terminal,witness))
    require(bodies['native'] == bodies['candidate'] and prompts['native'] == prompts['candidate'], 'Same original request/objective/represented prompt')
    diagnostics = {}
    for field in ('token_ids','raw_q'):
        n,c = arrays['native'][field],arrays['candidate'][field]
        index = next((i for i,(x,y) in enumerate(zip(n,c)) if x != y), None)
        diagnostics[field] = dict(first_different_zero_based_index=index, identical_prefix_count=index if index is not None else min(len(n),len(c)),
                                  native_value=n[index] if index is not None else None, candidate_value=c[index] if index is not None else None,
                                  full_sequences_equal=n == c)
    rejected = []
    body,response,terminal,witness = retained[1]
    for label, callback in [('wrong_HTTP_token_usage',lambda: parse_chat(body,dict(response,usage=dict(response['usage'],completion_tokens=1)),terminal)),
                            ('unfinished_native_terminal',lambda: parse_chat(body,response,dict(terminal,finished=False))),
                            ('uninstalled_candidate',lambda: check_binding(dict(witness['private_expand_binding'],installed=False),'candidate',True)),
                            ('zero_eligible_candidate',lambda: check_binding(dict(witness['private_expand_binding'],eligible_calls=0),'candidate',True))]:
        try: callback()
        except ValueError: rejected.append(label)
        else: raise AssertionError(label)
    require(all(pair[k] is False for k in ('performance_qualified','quality_qualified','whole_cycle_qualified','genuine_learner','automatic_promotion')), 'Pair qualification holds')
    rate_ratio = summaries['candidate']['descriptive_generated_tokens_per_second']/summaries['native']['descriptive_generated_tokens_per_second']
    report = dict(schema='e2b_private_expand_actor_compact_closed_readout_v1', passed=True,
        generated_UTC=datetime.now(timezone.utc).isoformat(), job_label=receipt['label'], actual_completed_UTC=receipt['finished_utc'],
        queue_C0_exit_code=0, queue_wall_seconds=receipt['wall_seconds'], pair_worker_wall_seconds=pair['wall_seconds'], arms=summaries,
        identical_original_request_and_prompt=True, exact_diagnostics=diagnostics,
        descriptive_rate_ratio_candidate_over_native=rate_ratio, descriptive_rate_difference_percent=100*(rate_ratio-1),
        matched_decode_speedup_qualified=False, actor_actual_operand_numerical_qualified=False, broader_fit_qualified=False,
        quality_qualified=False, whole_GRPO_cycle_qualified=False, automatic_promotion=False,
        complete_cycle='UNKNOWN; no tool execution/reward/K6/learner/update', MFU=None, bandwidth=None, board_energy=None,
        clock_scope='HTTP request wall including owner/resource gates, public transport, eager prefill, graph decode, sampler and passive observation; excludes startup/activation/tokenize/prefix-reset/arming and later witness RPC/cleanup',
        comparison_limits=['different sampled completions and lengths','one native-then-candidate pair','cold compilation/serial order/thermal/host effects','binding counters omit GPU graph replay execution','per-arm exact-across-arms flag is trivial for one internal original arm'],
        closure_scope='source-pin-selected/queue/actor-request/token-q/graph-eligibility/recorded-cleanup metadata; no model/DSO/header/trace/tensor bytes',
        source_pin_scope='nine selected current source files plus native runner digest joined to the issued127 map; full126 root source admission reused',
        gates_passed=12, focused_negative_controls=rejected, evidence=list(records.values()),
        resource=dict(CPU=44, CUDA_VISIBLE_DEVICES='', math_threads=1, RAM_limit_bytes=2**30, logical_read_bytes=sum(r['bytes'] for r in records.values()),
                      metadata_limit_bytes=CAP, single_limit_bytes=2*2**20, wall_seconds=time.perf_counter()-started,
                      max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, actual_GPU_framework_model_DSO_header_trace_archive_tensor_reads=0))
    out = H / (PREFIX + 'readout-v1.json')
    require(not out.exists(), 'Create-only owned readout')
    data = (json.dumps(report,indent=2,sort_keys=True)+'\n').encode()
    require(len(data) <= 32*1024, 'Compact readout bound')
    with out.open('xb') as f: f.write(data)
    os.chmod(out,0o444)
    print(json.dumps(dict(path=str(out),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                         diagnostics=diagnostics,wall_seconds=report['resource']['wall_seconds'],reads=report['resource']['logical_read_bytes'])))

if __name__ == '__main__': main()
