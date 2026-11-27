"""CPU stand-ins for the two model servers, for the pipeline test only.

`student`: answers the vLLM routes run.py and the harness use. It follows a fixed
script of tool calls (so real tools run against a real repository), writes them in
Gemma 4's native syntax with the real tokenizer and chat template, and reports
each token's log-probability under a tiny random model plus the currently loaded
LoRA adapter. Nothing is sampled: the test checks plumbing, not behaviour.

`teacher`: answers SGLang's /generate with input-token log-probabilities from a
tiny random model over the teacher vocabulary.

    stub_servers.py make-tiny DIR      # write both tiny models
    stub_servers.py student DIR PORT
    stub_servers.py teacher DIR PORT
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = Path('/alex/gemma_swe_artifacts/models')
STUDENT = 'gemma-4-e4b-it-qat-w4a16-ct'
LOCK = threading.Lock()
SCRIPT = [('run_command', dict(command='cd /workspace && ls')),
          ('write_file', dict(content='# opd smoke\n\ttab "quote" naïve ✓\n', filepath='OPD_SMOKE.md')),
          ('run_command', dict(command='cd /workspace && git status --short && git log -n 40 --stat | head -c 6000')),
          ('read_file', dict(filepath='OPD_SMOKE.md')),
          ('run_command', dict(command='cd /workspace && git log -n 40 --format=%H%n%s%n%b | head -c 6000')),
          ('run_command', dict(command='cd /workspace && git diff --stat')),
          ('submit_patch', {})]


def make_tiny(directory):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
    for name, vocabulary in (('student', 262144), ('teacher', 201024)):
        torch.manual_seed(len(name))
        text = Gemma4TextConfig(
            vocab_size=vocabulary, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, global_head_dim=8, vocab_size_per_layer_input=vocabulary,
            hidden_size_per_layer_input=2, layer_types=['sliding_attention', 'full_attention'], sliding_window=64,
            num_kv_shared_layers=0, max_position_embeddings=65536, final_logit_softcapping=30.0)
        config = Gemma4Config(text_config=text, vision_config=None, audio_config=None)
        Gemma4ForConditionalGeneration(config).save_pretrained(Path(directory) / name)


def token_logp(model, ids, start):
    """log p(ids[i] | ids[:i]) for i >= start."""
    with LOCK, torch.no_grad():
        tensor = torch.tensor([ids])
        logp = model(input_ids=tensor, use_cache=False).logits[0, start - 1:-1].float().log_softmax(-1)
        return logp.gather(-1, tensor[0, start:, None])[:, 0].tolist()


def gemma_value(value):
    return '<|"|>' + value + '<|"|>' if isinstance(value, str) else json.dumps(value)


def script_step(body):
    """The step after the last tool call still visible in the request; compaction keeps recent events."""
    step = 0
    for message in body['messages']:
        for made in message.get('tool_calls') or []:
            arguments = made['function']['arguments']
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            step = SCRIPT.index((made['function']['name'], arguments)) + 1
    return step


class Student:
    def __init__(self, directory):
        from peft import LoraConfig, get_peft_model
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODELS / STUDENT))
        self.model = get_peft_model(AutoModelForCausalLM.from_pretrained(str(Path(directory) / 'student')), LoraConfig(
            r=32, lora_alpha=32, lora_dropout=0., target_modules=r'.*\.(q_proj|v_proj)')).eval()
        self.adapter, self.sleeping, self.requests = None, False, []

    def prompt(self, body):
        messages = []
        for message in body['messages']:
            if message.get('tool_calls'):
                message = dict(message, tool_calls=[dict(c, function=dict(c['function'], arguments=json.loads(
                    c['function']['arguments']) if isinstance(c['function']['arguments'], str) else c['function']['arguments']))
                    for c in message['tool_calls']])
            messages.append(message)
        text = self.tokenizer.apply_chat_template(messages, tools=body.get('tools') or None, tokenize=False,
                                                  add_generation_prompt=True, **(body.get('chat_template_kwargs') or {}))
        return self.tokenizer(text, add_special_tokens=False)['input_ids']

    def route(self, method, path, body):
        if path == '/v1/models':
            return dict(object='list', data=[dict(id='gemma-4-e4b-base', root='/model'), dict(id=STUDENT, root=self.adapter)])
        if path == '/is_sleeping':
            return dict(is_sleeping=self.sleeping)
        if path.startswith('/sleep'):
            self.sleeping = True
            return {}
        if path == '/wake_up':
            self.sleeping = False
            return {}
        if path == '/reset_prefix_cache':
            return {}
        if path == '/requests':  # Test inspection: the parameters the harness actually sent.
            return self.requests
        if path == '/v1/unload_lora_adapter':
            assert body['lora_name'] == STUDENT
            self.adapter = None
            return {}
        if path == '/v1/load_lora_adapter':
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            with LOCK:
                result = set_peft_model_state_dict(self.model, load_file(body['lora_path'] + '/adapter_model.safetensors'))
            assert not result.unexpected_keys and body['lora_name'] == STUDENT and self.adapter is None
            self.adapter = body['lora_path']
            return {}
        if path == '/tokenize':
            ids = self.prompt(body)
            return dict(count=len(ids), max_model_len=32768, tokens=ids)
        if path == '/v1/chat/completions':
            assert not self.sleeping and body['model'] == STUDENT, 'requests must reach the awake adapter'
            prompt = self.prompt(body)
            self.requests.append({k: v for k, v in body.items() if k not in ('messages', 'tools')})
            step = script_step(body)
            if body.get('tools') and step < len(SCRIPT):
                name, arguments = SCRIPT[step]
                text = ('<|tool_call>call:' + name + '{' + ','.join(f'{k}:{gemma_value(v)}' for k, v in sorted(arguments.items()))
                        + '}<tool_call|><|tool_response>')
                message = dict(role='assistant', content=None, tool_calls=[dict(
                    id=f'call_{len(self.requests)}', type='function',
                    function=dict(name=name, arguments=json.dumps(arguments)))])
                finish = 'tool_calls'
            elif body.get('tools'):
                text, message, finish = 'Submitted.<turn|>', dict(role='assistant', content='Submitted.'), 'stop'
            else:  # The harness's context compaction asks for a summary without tools.
                reply = 'Summary: listed the repository and created OPD_SMOKE.md. Pending action: submit the patch.'
                text, message, finish = reply + '<turn|>', dict(role='assistant', content=reply), 'stop'
            output = self.tokenizer(text, add_special_tokens=False)['input_ids']
            logp = token_logp(self.model, prompt + output, len(prompt))
            return dict(id='chatcmpl-stub', object='chat.completion', created=0, model=STUDENT, prompt_token_ids=prompt,
                        choices=[dict(index=0, message=message, finish_reason=finish, token_ids=output, logprobs=dict(
                            content=[dict(token=f'token_id:{t}', logprob=l, bytes=None, top_logprobs=[])
                                     for t, l in zip(output, logp)]))],
                        usage=dict(prompt_tokens=len(prompt), completion_tokens=len(output),
                                   total_tokens=len(prompt) + len(output)))
        raise KeyError(path)


class Teacher:
    def __init__(self, directory):
        self.model = AutoModelForCausalLM.from_pretrained(str(Path(directory) / 'teacher')).eval()

    def route(self, method, path, body):
        if path in ('/health', '/v1/models'):
            return dict(data=[dict(id='Inkling-2-Mini')])
        if path == '/generate':
            ids, start = body['input_ids'], body['logprob_start_len']
            assert body['return_logprob'] and 0 <= start < len(ids) - 1
            # As SGLang does: one row per token from `start`, the first without a log-probability.
            logp = [None] + token_logp(self.model, ids, start + 1)
            return dict(text='', meta_info=dict(input_token_logprobs=[[l, t, None] for l, t in zip(logp, ids[start:])]))
        if path == '/tokenize':  # The harness counts context for compaction (a rough count is enough here).
            count = len(json.dumps(body.get('messages') or body.get('prompt') or '')) // 4
            return dict(count=count, max_model_len=32768, tokens=list(range(count)))
        if path == '/v1/chat/completions':  # run.py --teacher-generate: the teacher's own episodes, the same script.
            assert body['model'] == 'Inkling-2-Mini', body['model']
            step = script_step(body)
            if body.get('tools') and step < len(SCRIPT):
                name, arguments = SCRIPT[step]
                message = dict(role='assistant', content=None, tool_calls=[dict(
                    id=f'call_t{step}', type='function', function=dict(name=name, arguments=json.dumps(arguments)))])
                finish = 'tool_calls'
            else:
                message, finish = dict(role='assistant', content='Submitted.'), 'stop'
            return dict(id='chatcmpl-teacher-stub', object='chat.completion', created=0, model='Inkling-2-Mini',
                        choices=[dict(index=0, message=message, finish_reason=finish, logprobs=None)],
                        usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        raise KeyError(path)


def serve(backend, port):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, method):
            length = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(length) or b'{}') if length else {}
            try:
                status, value = 200, backend.route(method, self.path.split('?')[0] if method == 'GET' else self.path, body)
            except Exception as error:  # Surface stub failures to the caller as HTTP errors.
                status, value = 500, dict(error=f'{type(error).__name__}: {error}')
                print(json.dumps(dict(stub_error=value['error'], path=self.path))[:2000], file=sys.stderr, flush=True)
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            self.respond('GET')
        def do_POST(self):
            self.respond('POST')
        def log_message(self, *args):
            pass
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()


if __name__ == '__main__':
    if sys.argv[1] == 'make-tiny':
        make_tiny(sys.argv[2])
    else:
        torch.set_num_threads(4)
        serve((Student if sys.argv[1] == 'student' else Teacher)(sys.argv[2]), int(sys.argv[3]))
