"""Thin frozen-compactor wrapper with actual loopback HTTP request/response capture."""
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import subprocess
import copy

import real5_capture_runner_v1 as prior

REQUEST_KIND = ContextVar('real5_request_kind', default=None)
EXPECTED_SERVICE_URL = 'http://127.0.0.1:8023/v1'
HOSTED_TRANSFORM = prior.ROOT / 'benchmarks/agent-env/lib/python3.12/site-packages/litellm/llms/hosted_vllm/chat/transformation.py'
HOSTED_TRANSFORM_SHA = '52348955e21fd0bff3dfa5941c3f554cdacc3f0bcb32df22ac92152acbd81c28'
MESSAGE_SERIALIZATION = prior.ROOT / 'benchmarks/agent-env/lib/python3.12/site-packages/litellm/litellm_core_utils/prompt_templates/common_utils.py'
MESSAGE_SERIALIZATION_SHA = 'e90aef0bb008a2ac2af1f1dfaf74dc887b2920bdbc5e6add39b835f7223021d7'


def normalize_hosted_messages(messages):
    prepared = copy.deepcopy(messages)
    for message in prepared:
        if message.get('role') == 'assistant':
            # Exact diagnosed hosted-vLLM transformation for this text/tool actor.
            message.pop('thinking_blocks', None)
            message.pop('reasoning_content', None)
            if isinstance(message.get('content'), list):
                raise ValueError('structured assistant content is outside the pinned text/tool capture arm')
    # The installed common serializer drops top-level None fields from messages.
    return [{key: value for key, value in message.items() if value is not None} for message in prepared]


def install_message_preparation():
    if hashlib.sha256(HOSTED_TRANSFORM.read_bytes()).hexdigest() != HOSTED_TRANSFORM_SHA:
        raise ValueError('hosted-vLLM message transformation source drift')
    if hashlib.sha256(MESSAGE_SERIALIZATION.read_bytes()).hexdigest() != MESSAGE_SERIALIZATION_SHA:
        raise ValueError('hosted-vLLM message serialization source drift')
    from minisweagent.models.litellm_model import LitellmModel
    original = LitellmModel._prepare_messages_for_api

    def prepared(self, messages):
        return normalize_hosted_messages(original(self, messages))

    LitellmModel._prepare_messages_for_api = prepared


def install_context_tokenizer_capture(run_dir):
    sys.path.insert(0, str(prior.ROOT / 'benchmarks'))
    import resum_context
    if Path(resum_context.__file__).resolve() != prior.ROOT / 'benchmarks/resum_context.py':
        raise ValueError('original context manager module differs')
    original = resum_context.ContextManager.tokenize
    ordinal = 0

    def captured(self, messages, *, tools):
        nonlocal ordinal
        count, ids = original(self, messages, tools=tools)
        row = {'schema_version': 1, 'origin': 'actual_ContextManager_tokenize_return', 'ordinal': ordinal,
               'pid': os.getpid(), 'time_ns': time.time_ns(),
               'messages': copy.deepcopy(messages), 'tools': tools, 'input_tokens': count, 'input_token_ids': ids,
               'model': self.model if tools else self.summary_model,
               'chat_template_kwargs': None if tools else {'enable_thinking': False}}
        ordinal += 1
        output = Path(run_dir) / 'actual_tokenizer_calls_v2.jsonl'
        fd = os.open(output, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return count, ids

    resum_context.ContextManager.tokenize = captured


def explicit_neutral_request(kwargs):
    request, kind = prior.capture_request(kwargs)
    request = dict(request)
    extra = dict(request.get('extra_body', {}))
    # v1 has already added logprobs when it calls this wrapper for compaction.
    if extra.get('chat_template_kwargs') == {'enable_thinking': False}:
        kind = 'frozen_compactor'
    for container, controls in ((request, {'temperature': 1, 'top_p': 1, 'n': 1,
            'stream': False, 'presence_penalty': 0, 'frequency_penalty': 0}),
            (extra, {'top_k': 0, 'min_p': 0, 'repetition_penalty': 1,
                     'return_token_ids': True, 'return_tokens_as_token_ids': True,
                     'include_reasoning': True})):
        for key, value in controls.items():
            if key in container and container[key] != value:
                raise ValueError(f'nonneutral capture request: {key}')
            container[key] = value
    request['extra_body'] = extra
    return request, kind


def start_ticks(pid):
    return int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(') ', 1)[1].split()[19])


def install_proxy_binding(run_dir):
    original_popen = subprocess.Popen
    expected_upstream = os.environ['GRPO_LAB_K6_EXPECTED_BASE_URL']
    if expected_upstream != EXPECTED_SERVICE_URL:
        raise ValueError('exact owned training service endpoint required')
    proxy_script = str(prior.ROOT / 'benchmarks/telemetry_proxy.py')

    def bound_popen(argv, *args, **kwargs):
        proxy = isinstance(argv, list) and len(argv) > 1 and argv[1] == proxy_script
        if proxy:
            if (argv[0] != sys.executable or argv[argv.index('--upstream') + 1] != expected_upstream
                    or argv[argv.index('--output') + 1] != str(Path(run_dir) / 'llm_requests.jsonl')
                    or '--map-high-to-xhigh' in argv or '--normalize-system-messages' in argv):
                raise ValueError('frozen telemetry proxy command differs')
        process = original_popen(argv, *args, **kwargs)
        if proxy:
            row = {'schema_version': 1, 'command': argv, 'pid': process.pid,
                   'start_ticks': start_ticks(process.pid), 'upstream_endpoint': expected_upstream}
            path = Path(run_dir) / 'actual_telemetry_proxy_binding_v2.json'
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'w') as stream:
                json.dump(row, stream)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
        return process

    subprocess.Popen = bound_popen


def require_proxy(run_dir, url):
    from real5_live_witness_v1 import _socket_owner
    row = json.loads((Path(run_dir) / 'actual_telemetry_proxy_binding_v2.json').read_text())
    if row.get('upstream_endpoint') != os.environ['GRPO_LAB_K6_EXPECTED_BASE_URL']:
        raise ValueError('actual proxy upstream differs')
    pid = row['pid']
    actual_command = [item.decode() for item in (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0') if item]
    owner = _socket_owner(subprocess.check_output(['ss', '-H', '-ltnp', f'( sport = :{url.port} )'],
                                                  text=True, timeout=5), host=url.host, port=url.port)
    if owner != pid or start_ticks(pid) != row['start_ticks'] or actual_command != row['command']:
        raise ValueError('original proxy PID/start/command/listener differs')
    path = Path(run_dir) / 'actual_telemetry_proxy_listener_v2.json'
    listener = {'schema_version': 1, 'pid': pid, 'start_ticks': row['start_ticks'],
                'listen_host': url.host, 'listen_port': url.port, 'socket_owner_pid': owner,
                'upstream_endpoint': row['upstream_endpoint']}
    if path.exists():
        if json.loads(path.read_text()) != listener:
            raise ValueError('original proxy listener changed')
    else:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump(listener, stream)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
    return {'proxy_pid': pid, 'proxy_start_ticks': row['start_ticks'],
            'proxy_upstream_endpoint': row['upstream_endpoint'], 'proxy_listen_port': url.port,
            'proxy_listener_binding_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def install_http_capture(httpx, run_dir):
    original_send = httpx.Client.send
    output = Path(run_dir) / 'actual_http_calls.jsonl'
    ordinal = 0

    def captured_send(client, request, **kwargs):
        nonlocal ordinal
        if request.method != 'POST' or request.url.path != '/v1/chat/completions':
            return original_send(client, request, **kwargs)
        if request.url.scheme != 'http' or request.url.host not in ('127.0.0.1', '::1'):
            raise ValueError('raw K6 capture requires exact loopback HTTP')
        body = request.read()
        if len(body) > 8 * 1024 * 1024:
            raise ValueError('bounded capture request body exceeded')
        parsed = json.loads(body)
        if parsed.get('model') != prior.MODEL.split('/', 1)[1] or parsed.get('stream') is not False:
            raise ValueError('raw K6 request model/stream differs')
        kind = REQUEST_KIND.get()
        if kind not in ('agent', 'frozen_compactor'):
            raise ValueError('unclassified model request')
        proxy = require_proxy(run_dir, request.url)
        row = {'schema_version': 1, 'origin': 'actual_loopback_HTTP', 'ordinal': ordinal,
               'pid': os.getpid(), 'time_ns': time.time_ns(), 'request_kind': kind,
               'method': request.method, 'url': str(request.url),
               'request_body_utf8': body.decode(), 'request_body_sha256': hashlib.sha256(body).hexdigest(), **proxy}
        ordinal += 1
        try:
            response = original_send(client, request, **kwargs)
            raw = response.read()
            if response.history or str(response.url) != str(request.url):
                raise ValueError('model HTTP redirect is outside the pinned capture arm')
            if require_proxy(run_dir, request.url) != proxy:
                raise ValueError('original proxy changed during HTTP request')
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError('bounded capture response body exceeded')
            row.update(http_status=response.status_code, response_body_utf8=raw.decode(),
                       response_body_sha256=hashlib.sha256(raw).hexdigest())
            return response
        except BaseException as error:
            row.update(error_type=type(error).__name__, error=str(error))
            raise
        finally:
            fd = os.open(output, os.O_APPEND | os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'w') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())

    httpx.Client.send = captured_send


def main():
    if (os.environ.get('GRPO_LAB_BOUNDED_DOCKER') != '1'
            or os.environ.get('GRPO_LAB_EXACT_CONTEXT') != '1'
            or '--capture-training-data' not in sys.argv):
        raise RuntimeError('bounded exact-context capture invocation required')
    run_dir = Path(sys.argv[sys.argv.index('--output-dir') + 1]).resolve()
    if prior.ROOT / 'grpo_workstation_lab/experiments' not in run_dir.parents:
        raise ValueError('capture run escaped lab experiments')
    import httpx
    import litellm
    install_message_preparation()
    install_context_tokenizer_capture(run_dir)
    install_proxy_binding(run_dir)
    install_http_capture(httpx, run_dir)
    completion = litellm.completion

    def neutral_completion(*args, **kwargs):
        if args:
            raise ValueError('keyword-only exact runner required')
        request, kind = explicit_neutral_request(kwargs)
        token = REQUEST_KIND.set(kind)
        try:
            return completion(**request)
        finally:
            REQUEST_KIND.reset(token)

    litellm.completion = neutral_completion
    prior.main()


if __name__ == '__main__':
    main()
