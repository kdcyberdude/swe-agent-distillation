"""Additive all-call join with a source-pinned immutable recovery baseline."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
import ast

import group_rollout as original
from live_sampler_binding_v2 import bind_captured_completion
import vllm30_v2_natural14_live_witness_v1 as resident
from real5_capture_runner_v2 import normalize_hosted_messages
from qatservicev92_witness import stable


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def private_json(path):
    row, digest = resident._json(path)
    return row, {'path': str(path), 'sha256': digest}


def bash_tool():
    path = original.ROOT / 'benchmarks/vendor/mini-swe-agent/src/minisweagent/models/utils/actions_toolcall.py'
    for statement in ast.parse(path.read_text()).body:
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'BASH_TOOL'
                for target in statement.targets):
            return ast.literal_eval(statement.value)
    raise ValueError('pinned Bash tool schema absent')


def message_actions(message):
    require(isinstance(message, dict), 'parsed response message missing')
    tools = message.get('tool_calls') or []
    require(isinstance(tools, list), 'parsed response tool calls differ')
    reasoning = message.get('reasoning_content', message.get('reasoning'))
    if reasoning is None:
        reasoning = (message.get('provider_specific_fields') or {}).get('reasoning_content')
    return {'role': message.get('role'), 'content': message.get('content'), 'reasoning': reasoning,
            'tool_calls': [{'id': tool.get('id'), 'type': tool.get('type'),
                            'function': {key: (tool.get('function') or {}).get(key) for key in ('name', 'arguments')}}
                           for tool in tools], 'function_call': message.get('function_call')}


def bind_runner_context(request, response, call, context, *, learning_actions):
    require(message_actions(response['choices'][0].get('message')) == message_actions(
                call['response']['choices'][0].get('message')), 'raw HTTP/SDK parsed actions or reasoning differ')
    require(context.get('max_tokens') == request.get('max_tokens')
            and normalize_hosted_messages(context.get('messages', [])) == request.get('messages'),
            'serialized request/context messages or cap differ')
    if learning_actions:
        require(context.get('seed') == request.get('seed') and request.get('tools') == [bash_tool()],
                'serialized actor seed/tools differ')
    else:
        require(not request.get('tools') and request.get('chat_template_kwargs') == {'enable_thinking': False}
                and call.get('learning_actions') is False
                and call.get('request', {}).get('messages') == request.get('messages'),
                'serialized frozen compactor request/context differs')


def join_call(http, *, capture, resident_dir, selected, terminal, terminal_link, expected_seed, expected_proxy):
    require(http.get('origin') == 'actual_loopback_HTTP' and http.get('http_status') == 200
            and 'error_type' not in http and http.get('request_kind') in ('agent', 'frozen_compactor'),
            'clean classified actual HTTP response required')
    request_raw, response_raw = (http.get(key, '').encode() for key in ('request_body_utf8', 'response_body_utf8'))
    require(sha(request_raw) == http.get('request_body_sha256')
            and sha(response_raw) == http.get('response_body_sha256'), 'raw HTTP body digest differs')
    request, response = json.loads(request_raw), json.loads(response_raw)
    parsed = urlsplit(http.get('url', ''))
    require(http.get('method') == 'POST' and parsed.scheme == 'http'
            and parsed.hostname in ('127.0.0.1', '::1') and parsed.port is not None
            and parsed.path == '/v1/chat/completions' and not parsed.username and not parsed.password
            and not parsed.query and not parsed.fragment
            and parsed.hostname == expected_proxy.get('listen_host')
            and parsed.port == http.get('proxy_listen_port') == expected_proxy.get('listen_port')
            and http.get('proxy_listener_binding_sha256') == expected_proxy.get('listener_sha256')
            and http.get('proxy_pid') == expected_proxy.get('pid')
            and http.get('proxy_start_ticks') == expected_proxy.get('start_ticks')
            and http.get('proxy_upstream_endpoint') == expected_proxy.get('upstream_endpoint')
            == 'http://127.0.0.1:8023/v1', 'actual owned proxy/method/upstream differs')
    require(type(request.get('seed')) is int and request['seed'] == expected_seed, 'actual HTTP seed differs')
    require(request.get('include_reasoning') is True, 'complete reasoning/token metadata required')
    prompt = response.get('prompt_token_ids')
    require(isinstance(prompt, list) and prompt and all(type(x) is int and x >= 0 for x in prompt),
            'exact HTTP prompt IDs missing')
    cap = request.get('max_tokens')
    require(type(cap) is int and 0 < cap <= 2048 and len(prompt) <= 30720
            and len(prompt) + cap <= 32768, 'combined 32k request budget exceeded')
    native = terminal.get('native_request_id')
    require(isinstance(native, str) and native and terminal.get('request_id') == response.get('id'),
            'native/external request ID differs')
    prompt_sha = sha(json.dumps(prompt, separators=(',', ':')).encode())
    last = selected['workers'][-1]
    worker_paths = list(capture.glob(f"worker-{last['pid']}-{sha(native.encode())[:24]}-*.json"))
    require(worker_paths and len(worker_paths) <= cap, 'complete bounded last-PP worker tokens missing')
    records = [private_json(path) for path in worker_paths]
    records.sort(key=lambda item: item[0].get('position', -1))
    steps, step_links = [item[0] for item in records], [item[1] for item in records]
    require(all(step.get('kind') == 'worker_step' and step.get('pid') == last['pid']
                and step.get('position') == index and step.get('prompt_sha256') == prompt_sha
                and step.get('prompt_token_count') == len(prompt) for index, step in enumerate(steps)),
            'worker prompt/PID/positions differ')
    require(terminal.get('pid') in {row['pid'] for row in selected['unit_processes']},
            'native terminal PID outside the unchanged service')
    terminal_pid = terminal['pid']
    process = next(row for row in selected['unit_processes'] if row['pid'] == terminal_pid)
    activation, _ = resident._one(capture.parent / 'imports', f'activate-{terminal_pid}-*.json', pid=terminal_pid)
    boot = activation.get('boot_id')
    resident._receipt_process(activation, process, selected['invocation_id'], boot)
    module_name = 'vllm.v1.engine.output_processor'
    module, module_sha = resident._one(capture.parent / 'imports',
        f'import-{terminal_pid}-{boot}-{module_name.replace(".", "_")}.json', pid=terminal_pid)
    resident._receipt_process(module, process, selected['invocation_id'], boot)
    relative, installed_sha, staged_sha = resident.PINNED[module_name]
    require(module.get('event') == 'module_imported' and module.get('module') == module_name
            and module.get('module_file') == str((resident.STAGED / relative).resolve())
            and module.get('installed_sha256') == installed_sha and module.get('staged_sha256') == staged_sha
            and module.get('vllm_version') == resident.VERSION, 'native terminal import source differs')
    choice = (response.get('choices') or [{}])[0]
    require(terminal.get('stop_reason') == choice.get('stop_reason'), 'native/HTTP stop reason differs')
    result = bind_captured_completion(steps=steps, terminal=terminal, request_body=request,
                                     response=response, http_status=http['http_status'])
    require(len(prompt) + result['sampled_token_count'] <= 32768, 'captured segment exceeds 32k')
    pp_links = []
    for worker in selected['workers']:
        rank, pid = worker['pp_rank'], worker['pid']
        suffix = sha(native.encode())
        pre, pre_link = private_json(resident_dir / f'request-pp{rank}-{pid}-{suffix}.json')
        post, post_link = private_json(resident_dir / f'post-request-pp{rank}-{pid}-{suffix}.json')
        common = {'schema_version': 1, 'pid': pid, 'pp_rank': rank, 'boot_id': worker['boot_id'],
                  'invocation_id': selected['invocation_id'], 'native_request_id': native,
                  'policy_version': 'base', 'loaded_lora_adapter_ids': [],
                  'resident_receipt_sha256': worker['resident_sha256']}
        require(all(pre.get(key) == value and post.get(key) == value for key, value in common.items())
                and pre.get('event') == 'zero_adapter_request_registered' and pre.get('lora_request') is None
                and pre.get('prompt_sha256') == prompt_sha and pre.get('prompt_token_count') == len(prompt)
                and post.get('event') == 'selected_base_unchanged_after_native_finish'
                and post.get('request_receipt_sha256') == pre_link['sha256']
                and post.get('selected_base_identity_unchanged') is True
                and post.get('selected_tensors') == worker['selected_tensors']
                and post.get('quant_samples') == worker['quant_samples']
                and type(pre.get('time_ns')) is int and type(post.get('time_ns')) is int
                and post['time_ns'] >= pre['time_ns'], 'all-PP zero-adapter/selected-base finish differs')
        pp_links.append({'pp_rank': rank, 'before': pre_link, 'after': post_link})
    return {'request_kind': http['request_kind'], 'learning_actions': http['request_kind'] == 'agent',
            'prompt_sha256': prompt_sha, 'prompt_token_ids': prompt, 'result': result,
            'raw_http_request_sha256': http['request_body_sha256'],
            'raw_http_response_sha256': http['response_body_sha256'],
            'worker': step_links, 'native_terminal': terminal_link,
            'native_terminal_import_sha256': module_sha, 'all_pp': pp_links}


class AttemptValidator:
    def __init__(self, *, artifact, service, baseline_path=None, baseline_sha256=None,
                 recover_run_dir=None, join_output=None):
        self.artifact, self.service = Path(artifact), service
        self.seen_native, self.seen_files, self.seen_resident_files = set(), set(), set()
        self.baseline_path = Path(baseline_path) if baseline_path else None
        self.baseline_sha256 = baseline_sha256
        self.recover_run_dir = Path(recover_run_dir).resolve() if recover_run_dir else None
        self.join_output = Path(join_output) if join_output else None
        self.recovery_verified = False
        if self.baseline_path is None:
            require(not list((self.artifact / 'capture').glob('*.json')), 'training capture was not empty at admission')
            require(not list((self.artifact / 'resident').glob('*request-*.json')), 'actor PP request predates admission')
        else:
            require(self.recover_run_dir is not None and self.join_output is not None
                    and self.recover_run_dir not in self.join_output.resolve().parents,
                    'recovery requires explicit old attempt and separate additive join destination')
            self.check_baseline(initial=True)

    def check_baseline(self, initial=False):
        require(original.sha256(self.baseline_path) == self.baseline_sha256, 'root recovery baseline changed')
        baseline = json.loads(self.baseline_path.read_text())
        require(baseline.get('kind') == 'real5_capture_recovery_immutable_baseline_v1'
                and baseline.get('root_authorized_recovery') is True,
                'explicit root immutable baseline authorization required')
        pins = baseline.get('source_sha256', {})
        require(isinstance(pins, dict) and bool(pins), 'root baseline source pins absent')
        for relative, expected in pins.items():
            path = original.ROOT / relative
            require(not Path(relative).is_absolute() and original.ROOT in path.resolve().parents
                    and original.sha256(path) == expected, f'immutable baseline drift: {relative}')
        for name in ('result.json', 'training_calls.jsonl', 'context_requests.jsonl',
                     'actual_http_calls.jsonl', 'actual_tokenizer_calls_v2.jsonl', 'server_config.json'):
            relative = str((self.recover_run_dir / name).relative_to(original.ROOT))
            require(relative in pins, f'original completed episode is not root-pinned: {name}')
        selected_path = Path(baseline['selected_snapshot_path'])
        require(original.sha256(selected_path) == baseline.get('selected_snapshot_sha256'),
                'original selected snapshot changed')
        snapshot = json.loads(selected_path.read_text())
        live = snapshot.get('observed_live') or {}
        require(isinstance(live, dict) and live.get('observed_live') is True and snapshot.get('original_owner') ==
                baseline.get('original_service_owner'), 'original selected snapshot owner differs')
        selected = snapshot['selected']
        current = self.service.selected
        require(current is not None and stable(current) == stable(selected),
                'current selected service differs from the immutable original baseline')
        if initial:
            for directory, pattern in ((self.artifact / 'capture', '*.json'),
                                       (self.artifact / 'resident', '*request-*.json')):
                prefix = str(directory.relative_to(original.ROOT)) + '/'
                declared = {key for key in pins if key.startswith(prefix)
                            and Path(key).match(pattern)}
                actual = {str(path.relative_to(original.ROOT)) for path in directory.glob(pattern)}
                require(actual == declared, 'undeclared old capture or PP file at recovery admission')
            native = baseline.get('baseline_native_request_ids')
            require(isinstance(native, list) and len(native) == len(set(native)) == 24
                    and all(isinstance(value, str) and value for value in native),
                    'exact original24 native IDs missing or reused')
        return baseline

    def restore_verified_recovery(self, receipt_path, receipt_sha256):
        """Reuse the root-pinned completed all-call proof without actor regeneration."""
        require(self.baseline_path is not None and not self.recovery_verified
                and not self.seen_native, 'only a fresh immutable recovery validator may restore')
        baseline = self.check_baseline(initial=True)
        receipt_path = Path(receipt_path)
        require(original.sha256(receipt_path) == receipt_sha256, 'verified recovery receipt changed')
        receipt = json.loads(receipt_path.read_text())
        join_path = Path(receipt['complete_capture_join_path'])
        require(original.sha256(join_path) == receipt['complete_capture_join_sha256'],
                'verified recovery all-call join changed')
        evidence = json.loads(join_path.read_text())
        result = json.loads((self.recover_run_dir / 'result.json').read_text())
        require(receipt.get('status') == result.get('status') == 'complete'
                and receipt.get('rollout_id') == evidence.get('rollout_id') == result.get('rollout_id')
                and receipt.get('calls') == result.get('model_calls') == 24
                and receipt.get('resolved') == result.get('verification', {}).get('resolved')
                and receipt.get('complete_worker_native_HTTP_segment_join_verified') is True
                and receipt.get('optimizer_admission') is False
                and evidence.get('kind') == 'real5_complete_capture_join_v2'
                and evidence.get('status') == 'pass' and evidence.get('synthetic') is False
                and evidence.get('optimizer_admission') is False
                and evidence.get('immutable_recovery_baseline') == {
                    'path': str(self.baseline_path), 'sha256': self.baseline_sha256},
                'root-pinned recovered episode/receipt/join association differs')
        joins = evidence.get('joins', [])
        native = [join['result']['native_request_id'] for join in joins]
        require(len(joins) == len(set(native)) == 24
                and set(native) == set(baseline['baseline_native_request_ids']),
                'verified recovery native IDs incomplete or reused')
        capture_files, pp_files = set(), set()
        for join in joins:
            for link in [join['native_terminal'], *join['worker']]:
                path = Path(link['path'])
                relative = str(path.relative_to(original.ROOT))
                require(path.parent == self.artifact / 'capture'
                        and baseline['source_sha256'].get(relative) == link['sha256'],
                        'recovered worker/native link outside immutable baseline')
                require(path.name not in capture_files, 'recovered capture file reused')
                capture_files.add(path.name)
            for pair in join['all_pp']:
                for link in (pair['before'], pair['after']):
                    path = Path(link['path'])
                    relative = str(path.relative_to(original.ROOT))
                    require(path.parent == self.artifact / 'resident'
                            and baseline['source_sha256'].get(relative) == link['sha256'],
                            'recovered PP link outside immutable baseline')
                    require(path.name not in pp_files, 'recovered PP file reused')
                    pp_files.add(path.name)
        require(capture_files == {path.name for path in (self.artifact / 'capture').glob('*.json')}
                and pp_files == {path.name for path in (self.artifact / 'resident').glob('*request-*.json')},
                'unjoined capture or PP file while restoring recovery')
        self.seen_native, self.seen_files, self.seen_resident_files = set(native), capture_files, pp_files
        self.recovery_verified = True
        return receipt

    def __call__(self, run_dir, **kwargs):
        if self.baseline_path is not None:
            self.check_baseline()
            if not self.recovery_verified:
                require(Path(run_dir).resolve() == self.recover_run_dir,
                        'the root-pinned original attempt must be revalidated before fresh capture')
        receipt = original.validate_episode(run_dir, **kwargs)
        selected = self.service.selected
        require(selected is not None, 'fresh selected service witness missing')
        rows = original.jsonl(run_dir / 'actual_http_calls.jsonl')
        require(rows and len(rows) <= 96 and [row.get('ordinal') for row in rows] == list(range(len(rows))),
                'raw HTTP call sequence missing/duplicated')
        calls = original.jsonl(run_dir / 'training_calls.jsonl')
        contexts = original.jsonl(run_dir / 'context_requests.jsonl')
        tokenizations = original.jsonl(run_dir / 'actual_tokenizer_calls_v2.jsonl')
        require(tokenizations and [row.get('ordinal') for row in tokenizations] == list(range(len(tokenizations))),
                'actual tokenizer sequence missing/duplicated')
        agent_contexts = {row.get('segment_index'): row for row in contexts if row.get('request_kind') == 'agent'}
        summary_contexts = [row for row in contexts if row.get('request_kind') in (
            'summary', 'summary_rejected', 'summary_chunk', 'summary_chunk_rejected')]
        compactor = original.jsonl(run_dir / 'frozen_compactor_raw_calls.jsonl') if (
            run_dir / 'frozen_compactor_raw_calls.jsonl').exists() else []
        require(len(agent_contexts) == len(calls) and len(summary_contexts) == len(compactor),
                'complete actor/compactor context associations missing')
        require(sum(row.get('request_kind') == 'agent' for row in rows) == len(calls)
                and sum(row.get('request_kind') == 'frozen_compactor' for row in rows) == len(compactor),
                'actor/frozen-compactor capture counts differ')
        capture, directory = self.artifact / 'capture', self.artifact / 'resident'
        proxy, proxy_link = private_json(run_dir / 'actual_telemetry_proxy_binding_v2.json')
        listener, listener_link = private_json(run_dir / 'actual_telemetry_proxy_listener_v2.json')
        require(listener.get('pid') == proxy.get('pid') and listener.get('socket_owner_pid') == proxy.get('pid')
                and listener.get('start_ticks') == proxy.get('start_ticks')
                and listener.get('upstream_endpoint') == proxy.get('upstream_endpoint'), 'proxy/listener owner differs')
        proxy = {**proxy, **listener, 'listener_sha256': listener_link['sha256']}
        proxy_command = proxy.get('command', [])
        require(proxy_command[:2] == [str(original.AGENT_PYTHON), str(original.ROOT / 'benchmarks/telemetry_proxy.py')]
                and proxy_command[proxy_command.index('--upstream') + 1] == 'http://127.0.0.1:8023/v1'
                and proxy_command[proxy_command.index('--output') + 1] == str(run_dir / 'llm_requests.jsonl')
                and '--map-high-to-xhigh' not in proxy_command and '--normalize-system-messages' not in proxy_command,
                'original proxy exact command differs')
        terminal_paths = [path for path in capture.glob('terminal-*.json') if path.name not in self.seen_files]
        terminals = [private_json(path) for path in terminal_paths]
        by_external = {row.get('request_id'): (row, link) for row, link in terminals}
        require(len(by_external) == len(terminals) == len(rows), 'native terminal count/uniqueness differs')
        joins = []
        used_agent, used_compactor = set(), set()
        previous_http_time = 0
        for http in rows:
            response = json.loads(http.get('response_body_utf8', '{}'))
            external = response.get('id')
            require(external in by_external, 'HTTP/native terminal join missing')
            terminal, link = by_external.pop(external)
            require(terminal.get('native_request_id') not in self.seen_native, 'native request reused across attempts')
            joined = join_call(http, capture=capture, resident_dir=directory, selected=selected,
                               terminal=terminal, terminal_link=link, expected_seed=kwargs['seed'], expected_proxy=proxy)
            source = calls if joined['learning_actions'] else compactor
            matches = [(index, call) for index, call in enumerate(source)
                       if call.get('response', {}).get('id') == external]
            require(len(matches) == 1, 'raw HTTP/runner response association differs')
            index, call = matches[0]
            used = used_agent if joined['learning_actions'] else used_compactor
            require(index not in used, 'runner response reused')
            used.add(index)
            raw_response = json.loads(http['response_body_utf8'])
            raw_request = json.loads(http['request_body_utf8'])
            candidates = [row for row in tokenizations
                if row.get('origin') == 'actual_ContextManager_tokenize_return'
                and row.get('pid') == http.get('pid') and type(row.get('time_ns')) is int
                and previous_http_time < row['time_ns'] <= http.get('time_ns', -1)
                and normalize_hosted_messages(row.get('messages', [])) == raw_request.get('messages')
                and row.get('tools') is joined['learning_actions']
                and row.get('model') == raw_request.get('model')]
            require(candidates, 'actual selected-request tokenizer return missing')
            tokenizer = candidates[-1]
            require(tokenizer.get('input_token_ids') == joined['prompt_token_ids']
                    and tokenizer.get('input_tokens') == len(joined['prompt_token_ids']),
                    'actual tokenizer/worker/native/HTTP prompt IDs differ')
            joined['actual_tokenizer_ordinal'] = tokenizer['ordinal']
            previous_http_time = http['time_ns']
            if joined['learning_actions']:
                context = agent_contexts.get(index, {})
                bind_runner_context(raw_request, raw_response, call, context, learning_actions=True)
                require(call.get('segment_index') == index
                        and joined['prompt_token_ids'] == call.get('prompt_token_ids')
                        and joined['result']['generated_token_ids'] == call.get('completion_token_ids')
                        and joined['result']['raw_model_logprobs'] == call.get('selected_logprobs'),
                        'worker/native/HTTP/learning segment differs')
                require(context.get('input_token_ids') == joined['prompt_token_ids'], 'serialized actor context tokens differ')
                joined['segment_index'] = index
            else:
                require(call.get('learning_actions') is False, 'compactor became learning actions')
                context = summary_contexts[index]
                bind_runner_context(raw_request, raw_response, call, context, learning_actions=False)
                require(context.get('input_tokens') == len(joined['prompt_token_ids'])
                        and ('input_token_ids' not in context or context['input_token_ids'] == joined['prompt_token_ids'])
                        and tokenizer.get('chat_template_kwargs') == {'enable_thinking': False},
                        'exact frozen compactor tokenizer/context prompt differs')
            self.seen_native.add(joined['result']['native_request_id'])
            joins.append(joined)
        require(not by_external and len(used_agent) == len(calls) and len(used_compactor) == len(compactor),
                'unjoined HTTP or runner request')
        new_paths = [path for path in capture.glob('*.json') if path.name not in self.seen_files]
        joined_paths = {Path(link['path']).name for join in joins for link in
                        [join['native_terminal'], *join['worker']]}
        require({path.name for path in new_paths} == joined_paths, 'unjoined worker/native capture receipt')
        self.seen_files.update(joined_paths)
        pp_paths = {Path(link['path']).name for join in joins for pair in join['all_pp']
                    for link in (pair['before'], pair['after'])}
        new_pp_paths = {path.name for path in directory.glob('*request-*.json')
                        if path.name not in self.seen_resident_files}
        require(new_pp_paths == pp_paths, 'unjoined all-PP request or finish receipt')
        self.seen_resident_files.update(pp_paths)
        if self.baseline_path is not None and not self.recovery_verified:
            require(self.seen_native == set(json.loads(self.baseline_path.read_text())['baseline_native_request_ids']),
                    'recovered original native IDs differ from root baseline')
        output = self.join_output if not self.recovery_verified and self.join_output else run_dir / 'complete_capture_join_v2.json'
        evidence = {'schema_version': 2, 'kind': 'real5_complete_capture_join_v2',
                    'origin': 'live_receipts', 'status': 'pass', 'synthetic': False,
                    'rollout_id': receipt['rollout_id'], 'joins': joins,
                    'actual_http_calls_sha256': original.sha256(run_dir / 'actual_http_calls.jsonl'),
                    'actual_telemetry_proxy_binding': proxy_link,
                    'actual_telemetry_proxy_listener': listener_link,
                    'actual_tokenizer_calls_sha256': original.sha256(run_dir / 'actual_tokenizer_calls_v2.jsonl'),
                    'selected_resident_evidence_scope': 'selected_bytes_and_quant_structure',
                    'full_resident_weight_equivalence_verified': False,
                    'numerical_actor_qualification': False, 'optimizer_admission': False}
        if self.baseline_path is not None:
            evidence['immutable_recovery_baseline'] = {'path': str(self.baseline_path), 'sha256': self.baseline_sha256}
        import os
        fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump(evidence, stream, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.recovery_verified = self.baseline_path is not None
        return {**receipt, 'complete_capture_join_path': str(output),
                'complete_capture_join_sha256': original.sha256(output),
                'complete_worker_native_HTTP_segment_join_verified': True,
                'frozen_compactor_calls': len(compactor), 'optimizer_admission': False}
