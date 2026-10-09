"""Held CPU readout of two returned shared-BASE requests; original GPU C1 retained."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'
PREFIX = 'grpo31-shared-BASE-first-decision-resume-20261008'
PREP = HERE / (PREFIX + '-CPU-retained-readout-preparation-v1.json')
ACTUAL = HERE / (PREFIX + '-CPU-retained-readout-admitted-plan-v1.json')
FORBIDDEN = ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')
BASIS = 'shared_native_backbone_independent_current_head'
BASE_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    require(Path(path).stat().st_size <= 2 * 2**20, 'Bounded metadata/request file')
    return json.loads(Path(path).read_text())


def original_function(path, name, namespace):
    tree = ast.parse(Path(path).read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    require(not function.decorator_list, 'Pure original function without wrappers')
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def pure_functions():
    namespace = {'hashlib': hashlib, 'json': json, 'math': math,
        'source': SimpleNamespace(require=require), 'head': SimpleNamespace(BASIS=BASIS)}
    density = original_function(ADAPTERS / 'native_current_head_verify_v1.py', 'verify_density_rows', namespace)
    namespace = {'require': require, 'math': math, 'THRESHOLDS': {'mean_abs': .02, 'max_abs': .10}}
    parity = original_function(ADAPTERS / 'native_current_density_probe_v1.py', 'parity', namespace)
    geometry_tree = ast.parse((ADAPTERS / 'single5090_native_policy_geometry_v1.py').read_text())
    geometry = ast.literal_eval(next(node.value for node in geometry_tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'GEOMETRY' for target in node.targets)))
    resident = original_function(ADAPTERS / 'single5090_native_policy_geometry_v1.py', 'validate_resident',
        {'common': SimpleNamespace(require=require), 'GEOMETRY': geometry})
    return density, parity, resident


def admission(path, output):
    held, plan = read(PREP), read(path)
    require(path == ACTUAL and output.parent == HERE and not output.exists(), 'Exact append-only CPU route')
    require(set(plan) - set(held) == {'root_source_admission'} and plan['default_off'] is False
        and plan['dispatch_admitted'] is True, 'Explicit root CPU authority only')
    for key, value in held.items():
        if key not in ('default_off', 'dispatch_admitted', 'source_sha256'):
            require(plan[key] == value, 'Protected readout field changed: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and sha(review['path']) == review['sha256'], 'Root review binding')
    wanted = {**held['source_sha256'], str(PREP): sha(PREP), review['path']: review['sha256']}
    require(plan['source_sha256'] == wanted, 'Exact held sources and root review')
    for name, digest in wanted.items():
        require(sha(name) == digest, 'Immutable retained/source input changed: ' + name)
    queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / held['CPU_job_label']
    job, launch = read(queue / 'job.json'), read(queue / 'launch.json')
    command = ['/usr/bin/python3', str(Path(__file__).resolve()), '--run', '--plan', str(path), '--output', str(output)]
    require(job['kind'] == 'cpu' and job['gpus'] == launch['gpus'] == []
        and job['cpu_threads'] == job['worker_threads'] == 1 and job['max_ram_gib'] == 2
        and job['timeout_seconds'] == 120 and job['environment'] == {}
        and job['default_off'] is False and job['dispatch_allowed'] is True
        and job['command'] == launch['command'] == command
        and launch['job_sha256'] == sha(queue / 'job.json')
        and launch['source_sha256'] == job['source_sha256'] == dict(wanted, **{str(path): sha(path)}),
        'Exact CPU-only one-core2GiB120s queue route')
    return plan


def receipt_case(artifact, role, manifest, owner, resident, density, parity):
    body = read(artifact / role / 'request.json')
    response = read(artifact / role / 'response.json')
    transport = read(artifact / role / 'transport.json')
    raw_body = (artifact / role / 'request-body.raw.json').read_bytes()
    raw_response = (artifact / role / 'response-body.raw.json').read_bytes()
    require(json.loads(raw_body) == body and json.loads(raw_response) == response
        and transport['owner'] == owner and transport['status'] == 200
        and transport['manifest_sha256'] == sha(artifact / 'manifest.json')
        and transport['raw_request_body_sha256'] == hashlib.sha256(raw_body).hexdigest()
        and transport['raw_response_body_sha256'] == hashlib.sha256(raw_response).hexdigest()
        and transport['body_sha256'] == sha(artifact / role / 'request.json')
        and transport['response_sha256'] == sha(artifact / role / 'response.json'), 'Exact returned HTTP/native service epoch')
    choice = response['choices'][0]
    prompt = response['prompt_token_ids'] if role == 'summary' else choice['prompt_token_ids']
    tokens = choice['token_ids']
    logs = [row['logprob'] for row in choice['logprobs']['content']] if role == 'summary' else choice['logprobs']['token_logprobs']
    require(body['model'] == response['model'] == manifest['current_head_capture']['policy_alias']
        and len(tokens) == len(logs) and all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in logs)
        and len(prompt) + len(tokens) <= 32768, 'Exact finite represented prompt and selected outputs')
    terminals = [(path, read(path)) for path in (artifact / 'capture').glob('terminal-*.json')]
    selected = [(path, row) for path, row in terminals if row['request_id'] == response['id']]
    require(len(selected) == 1, 'One returned native terminal')
    terminal_path, terminal = selected[0]
    native = terminal['native_request_id']
    digest = hashlib.sha256(native.encode()).hexdigest()
    pid = resident['pid']
    paths = {prefix: [artifact / 'capture' / (prefix + '-' + str(pid) + '-' + digest[:24] + '-' + str(i) + '.json')
        for i in range(len(tokens))] for prefix in ('worker', 'current-head-raw', 'current-head-worker')}
    workers, raw, committed = ([read(path) for path in paths[prefix]] for prefix in paths)
    require(terminal['generated_token_ids'] == tokens and terminal['finish_reason'] == choice['finish_reason']
        and [row['sampled_token_id'] for row in workers] == tokens
        and [row['raw_model_logprob'] for row in workers] == logs, 'Exact native terminal and returned selected scores')
    if role == 'summary':
        sys.path.insert(0, str(ADAPTERS))
        from live_sampler_binding_v2 import bind_captured_completion
        joined = bind_captured_completion(steps=workers, terminal=terminal, request_body=body, response=response, http_status=200)
    else:
        from live_sampler_density_capture_v1 import finish_call
        require(len(prompt) == 32760 and len(tokens) == body['max_tokens'] == 8 and body['ignore_eos'] is True
            and body['prompt'] == prompt and response['usage']['completion_tokens'] == 8, 'Original synthetic full-prefill capacity')
        joined = finish_call(steps=workers, returned_ids=tokens, finish_reason=terminal['finish_reason'],
            stop_reason=terminal['stop_reason'], completion_tokens=response['usage']['completion_tokens'])
        require(all(body[key] == row['requested'][key] for row in workers for key in
            ('temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'frequency_penalty', 'repetition_penalty')),
            'Original completion sampling parameters')
    case = {'prompt': prompt, 'generated': tokens, 'server_scores': [row['sampling_logprob'] for row in workers]}
    current = density(case, workers, raw, committed)
    for row in raw + committed:
        require(row['pid'] == pid and row['invocation_id'] == owner['invocation_id']
            and row['actor_manifest_sha256'] == sha(artifact / 'manifest.json') and row['policy_version'] == 'base'
            and row['policy_checkpoint'] == manifest['current_head_capture']['policy_checkpoint']
            and row['base_checkpoint_sha256'] == BASE_SHA and row['raw_logits_shape'] == [262144],
            'Actual native head provenance; hash receipts are not retained full logits')
    for row in committed:
        require(sha(artifact / 'capture' / row['raw_current_receipt']) == row['raw_current_receipt_sha256'],
            'Exact raw-to-committed current witness')
    request_path = artifact / 'resident' / ('request-pp0-' + str(pid) + '-' + digest + '.json')
    post_path = artifact / 'resident' / ('post-request-pp0-' + str(pid) + '-' + digest + '.json')
    request, post = read(request_path), read(post_path)
    for record in (resident, request, post):
        require(record['pid'] == pid and record['pp_rank'] == 0 and record['invocation_id'] == owner['invocation_id']
            and record['policy_version'] == 'base' and record['loaded_lora_adapter_ids'] == []
            and record['boot_id'] == resident['boot_id'], 'Same immutable zero-adapter physical worker')
    require(request['lora_request'] is None and request['native_request_id'] == post['native_request_id'] == native
        and request['prompt_token_count'] == len(prompt) and request['prompt_sha256'] == raw[0]['prompt_sha256']
        and request['resident_receipt_sha256'] == post['resident_receipt_sha256'] == sha(artifact / 'resident' / ('resident-pp0-' + str(pid) + '.json'))
        and post['request_receipt_sha256'] == sha(request_path) and post['selected_base_identity_unchanged'] is True
        and post['all60_layer_identity_unchanged'] is True and post['selected_tensors'] == resident['selected_tensors']
        and post['quant_samples'] == resident['quant_samples'] and post['time_ns'] >= request['time_ns'],
        'Original zero-adapter request/session and post-request identity')
    return {'role': role, 'response_id': response['id'], 'native_request_id': native, 'prompt_tokens': len(prompt),
        'tokens': len(tokens), 'current_native_vs_actual_sampling': parity(current, case['server_scores']),
        'raw_current_vs_HTTP': parity(current, logs), 'native_HTTP_binding': joined,
        'current_native_logprobs': current, 'raw_HTTP_logprobs': logs, 'generated_token_ids': tokens,
        'prompt_token_ids': prompt, 'native_tensor_values_retained': False,
        'density_scope': BASIS, 'independent_full_policy_forward': False}


def assess(plan):
    sys.path.insert(0, str(ADAPTERS))
    evidence = plan['evidence']
    gpu_job, gpu_launch, gpu_receipt, phase = (read(evidence[name]['path']) for name in ('GPU_job', 'GPU_launch', 'GPU_receipt', 'GPU_phase'))
    require(gpu_receipt['exit_code'] == 1 and not gpu_receipt['timed_out']
        and phase['error']['prior_error'] is None and 'pidfd_open' in phase['error']['cleanup_error']
        and phase['cleanup'] is None and phase['result']['status'] == 'current31b_full_prefill_and_original_SUMMARY_shared_owner_first_decision_complete'
        and gpu_launch['job_sha256'] == sha(evidence['GPU_job']['path'])
        and gpu_job['source_sha256'] == gpu_launch['source_sha256'], 'Original failed GPU cleanup remains C1')
    artifact = Path(phase['service_artifact_root'])
    manifest, owner = read(artifact / 'manifest.json'), read(artifact / 'parent_owned_v1.json')
    cleanup = read(evidence['root_cleanup']['path'])
    require(cleanup['owner'] == owner and cleanup['status'] == 'OWNED_SERVICE_DRAINED_AND_PRIVATE_TMP_RECONCILED'
        and cleanup['cleanup']['terminal']['main_pid'] == 0 and cleanup['cleanup']['private_TMP']['removed'] is True
        and cleanup['exact_saved_owner_epoch_revalidated'] is True and cleanup['pidfd_features_verified'] is True
        and cleanup['original_GPU_C1_and_results_unchanged'] is True, 'Separate exact saved-owner cleanup, no GPU status promotion')
    contract = read(artifact / 'summary/shared-role-actual-owner-contract.json')
    require(contract['same_real_physical_owner_explicit'] is True and contract['ACTING']['owner'] == contract['SUMMARY']['owner'] == owner
        and contract['zero_adapter_BASE_required'] is True and contract['original_distinct_owner_binding_eligible'] is False,
        'Original explicit diagnostic shared owner; no collector authority')
    resident_paths = list((artifact / 'resident').glob('resident-pp0-*.json'))
    require(len(resident_paths) == 1, 'One retained physical PP1 resident')
    resident = read(resident_paths[0])
    density, parity, validate_resident = pure_functions()
    validate_resident(resident)
    nonce = original_function(ADAPTERS / 'native_current_head_verify_v2.py', 'activation_nonce',
        {'re': __import__('re'), 'source': SimpleNamespace(require=require, load=read, sha=sha,
            ROOT=ROOT, LAB=ROOT / 'grpo_workstation_lab')})
    require(nonce(artifact, manifest, {'pid': resident['pid']}, owner['invocation_id'], resident) == resident['boot_id'],
        'Original resident activation/import identity')
    installed = read(artifact / 'imports' / ('current-head-' + str(resident['pid']) + '.json'))
    require(installed['pid'] == resident['pid'] and installed['invocation_id'] == owner['invocation_id']
        and installed['manifest_sha256'] == sha(artifact / 'manifest.json')
        and installed['source_sha256'] == manifest['source_sha256'] and installed['density_basis'] == BASIS
        and installed['trace_replay_enabled'] is False and installed['policy_unchanged_single_update_required'] is True,
        'Actual independent CURRENT scorer install and unchanged sources')
    capacity = receipt_case(artifact, 'capacity', manifest, owner, resident, density, parity)
    summary = receipt_case(artifact, 'summary', manifest, owner, resident, density, parity)
    operand = read(evidence['original_SUMMARY_operand']['path'])
    require((artifact / 'summary/request-body.raw.json').read_bytes() == operand['request_body_utf8'].encode()
        and summary['prompt_token_ids'] == operand['baseline_prompt_token_ids'], 'Fixed original PP3 represented SUMMARY input')
    baseline = operand['baseline_generated_token_ids']
    matched = []
    prefix_equal = True
    for index, (old, new) in enumerate(zip(baseline, summary['generated_token_ids'])):
        if prefix_equal and old == new:
            matched.append(index)
        prefix_equal = prefix_equal and old == new
    comparison = parity([summary['current_native_logprobs'][i] for i in matched],
        [operand['baseline_original_behavior_logprobs'][i] for i in matched]) if matched else None
    # The old full raw capture is source-pinned. No arbitrary response/seed is used as reference.
    line_index = operand['original_HTTP_record']['zero_based_line_index']
    with Path(operand['original_HTTP_record']['path']).open('rb') as stream:
        for ordinal, raw in enumerate(stream):
            require(len(raw) <= 2 * 2**20 and ordinal <= 120, 'Original bounded HTTP record')
            if ordinal == line_index:
                original = json.loads(raw)
                break
        else:
            raise ValueError('Original PP3 SUMMARY record absent')
    require(original['request_body_utf8'] == operand['request_body_utf8']
        and original['response_body_sha256'] == operand['original_response_body_sha256']
        and original['request_kind'] == 'frozen_compactor', 'Original PP3 source operand and frozen role')
    for result in (capacity, summary):
        result.pop('prompt_token_ids')
    return dict(schema='grpo31_shared_BASE_retained_CPU_readout_v1', status='RETAINED_SHARED_BASE_REQUEST_WITNESSES_CHECKED',
        original_GPU_exit_code=1, original_GPU_C1_promoted=False, separate_root_cleanup_verified=True,
        physical_owner=owner, capacity=capacity, SUMMARY=summary,
        PP3_to_PP1_diagnostic={'same_original_request_prompt': True, 'matched_selected_action_indices': matched,
            'matched_selected_action_count': len(matched), 'original_output_tokens': len(baseline),
            'actual_PP1_output_tokens': summary['tokens'], 'matched_prefix_scalar_parity': comparison,
            'same_autoregressive_history_required': True, 'higher_precision_or_full_logits_reference_available': False,
            'numerical_qualification': False},
        earned_scope='Two fixed returned diagnostic requests: native HTTP/token/sampling binding, zero-adapter role/session identity and retained independent selected CURRENT head checks. Capacity is synthetic, SUMMARY is one fixed original operand.',
        missing=['Higher-precision/full-vocabulary numerical references and independent full-policy PP3/PP1 forward values were not retained; hashes cannot reconstruct them.',
            'Fresh whole shared-service lifecycle C0; v1 controller failed after requests and separate cleanup does not replace that receipt.',
            'Original ACTING task-action CURRENT coverage, frozen SUMMARY full-policy density, full GRPO cycle/learner gradients, K6 and equivalent-quality performance.'],
        next_GPU_decision='Reuse this retained fixed-input selected-head evidence. Only missing affected-operation/reference or fresh-lifecycle proof needs a new bounded diagnostic under original caps; never replay completed episodes.',
        optimizer_admission=False, K6_admission=False, SUMMARY_full_policy_density_qualified=False,
        original_collector_binding_eligible=False, full_cycle_admission=False, quality_admission=False,
        performance_qualified=False, evidence=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('DEFAULT_OFF'); return
    began = time.monotonic()
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'One CPU, no visible GPU')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original CPU110s bound'))); signal.alarm(110)
    plan = admission(args.plan.resolve(), args.output.resolve())
    result = assess(plan)
    require(not any(name in sys.modules for name in FORBIDDEN), 'No framework imports')
    result['CPU_plan'] = {'path': str(args.plan.resolve()), 'sha256': sha(args.plan)}
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic()-began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'GPU_HTTP_framework_service_calls': 0}
    require(result['CPU_resources']['wall_seconds'] <= 110 and result['CPU_resources']['peak_RSS_bytes'] <= 2 * 2**30, 'Strict CPU cost cap')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
