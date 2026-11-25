"""A CPU stand-in for the model server, for smoke runs of the ADK actors (inkling_rollouts.py --stub-model).

Answers /v1/models and /v1/chat/completions (plain or streamed) with a fixed script of native tool calls:
list the workspace, write a file, submit. Nothing is generated: it checks plumbing (actor start, tools run in
the task's environment, patch submission, official verification), not behaviour. Standard library only.

    python3 stub_model.py PORT
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import time

MODEL = 'Inkling-2-Mini'
SCRIPT = [('run_command', dict(command='cd /workspace && ls && git status --short && python --version')),
          ('run_command', dict(command='cd /workspace && echo stub > STUB_SMOKE.txt && git status --short')),
          ('submit_patch', {})]


def reply(messages):
    """The next scripted call, by the number of tool results already in the conversation."""
    step = sum(m.get('role') == 'tool' for m in messages)
    if step >= len(SCRIPT):
        return dict(role='assistant', content='Done.'), 'stop'
    name, arguments = SCRIPT[step]
    call = dict(id=f'call_{step}', type='function', function=dict(name=name, arguments=json.dumps(arguments)))
    return dict(role='assistant', content='', tool_calls=[call]), 'tool_calls'


class Handler(BaseHTTPRequestHandler):
    def send(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip('/') in ('/v1/models', '/models'):
            self.send(dict(object='list', data=[dict(id=MODEL, object='model', owned_by='stub')]))
        elif self.path in ('/health', '/v1/health'):
            self.send({})
        else:
            self.send(dict(error='not found'), 404)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        if self.path.rstrip('/') == '/tokenize':  # Prompt length for the host's output budget: a rough count.
            self.send(dict(count=len(json.dumps(request.get('messages') or [])) // 4 + 1))
            return
        if not self.path.rstrip('/').endswith('/chat/completions'):
            self.send(dict(error='not found'), 404)
            return
        message, finish = reply(request.get('messages') or [])
        usage = dict(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        head = dict(id=f'stub-{time.time_ns()}', created=int(time.time()), model=request.get('model') or MODEL)
        if not request.get('stream'):
            self.send(dict(head, object='chat.completion', usage=usage,
                           choices=[dict(index=0, message=message, finish_reason=finish, logprobs=None)]))
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        delta = dict(message)
        if 'tool_calls' in delta:
            delta['tool_calls'] = [dict(call, index=0) for call in delta['tool_calls']]
        for chunk in (dict(index=0, delta=delta, finish_reason=None),
                      dict(index=0, delta={}, finish_reason=finish)):
            self.wfile.write(b'data: ' + json.dumps(dict(head, object='chat.completion.chunk', choices=[chunk],
                                                         usage=usage)).encode() + b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')

    def log_message(self, *args):
        sys.stderr.write('%s %s\n' % (time.strftime('%H:%M:%S'), args[0] % args[1:]))


if __name__ == '__main__':
    ThreadingHTTPServer(('0.0.0.0', int(sys.argv[1])), Handler).serve_forever()
