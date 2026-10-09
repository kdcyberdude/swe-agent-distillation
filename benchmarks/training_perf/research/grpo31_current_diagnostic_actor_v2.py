"""Original V1 worker/request with separately declared 840/520/35 second caps."""
import ast
import hashlib
from pathlib import Path

ORIGINAL_PATH = Path(__file__).with_name('grpo31_current_diagnostic_actor_v1.py')
ORIGINAL_SHA = 'a8755846a535bbfde0dfc0f24fa58b9cd5f34077d95f08827d9cdc1151c84890'
raw = ORIGINAL_PATH.read_bytes()
if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Immutable actor V1 changed')
_tree = ast.parse(raw)
_tree.body = [node for node in _tree.body if not isinstance(node, ast.If)]
SEAMS = dict(core=0, site=0, service=0, capacity_http=0, short_http=0, stop=0,
             raw_request=0, raw_response=0, raw_transport=0)
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Import) and len(_node.names) == 1 and _node.names[0].name == 'grpo31_current_diagnostic_v1':
        _node.names[0].name = 'grpo31_current_diagnostic_v2'; SEAMS['core'] += 1
    if isinstance(_node, ast.Constant):
        if _node.value == 'grpo31_current_diagnostic_site_v1':
            _node.value = 'grpo31_current_diagnostic_site_v2'; SEAMS['site'] += 1
        elif _node.value == 4500: _node.value = 840; SEAMS['service'] += 1
        elif _node.value == 3000: _node.value = 520; SEAMS['capacity_http'] += 1
        elif _node.value == 180: _node.value = 35; SEAMS['short_http'] += 1
    if isinstance(_node, ast.keyword) and _node.arg == 'timeout_stop_seconds':
        if ast.literal_eval(_node.value) != 90: raise ValueError('Original stop cap changed')
        _node.value = ast.Constant(20); SEAMS['stop'] += 1
_request = next(node for node in _tree.body if isinstance(node, ast.FunctionDef) and node.name == 'request')
for _index, _node in reversed(list(enumerate(_request.body))):
    _text = ast.unparse(_node)
    if _text == "d.write(out / 'request.json', body)":
        _request.body[_index + 1:_index + 1] = ast.parse("with (out / 'request-body.raw.json').open('xb') as stream:\n    stream.write(json.dumps(body).encode())").body
        SEAMS['raw_request'] += 1
    elif _text == 'value = json.loads(raw)':
        _request.body[_index:_index] = ast.parse("with (out / 'response-body.raw.json').open('xb') as stream:\n    stream.write(raw)").body
        SEAMS['raw_response'] += 1
    elif _text == "d.write(out / 'transport.json', transport)":
        _request.body[_index:_index] = ast.parse("transport.update(raw_request_body_sha256=d.sha(out / 'request-body.raw.json'), raw_response_body_sha256=d.sha(out / 'response-body.raw.json'))").body
        SEAMS['raw_transport'] += 1
if any(count != 1 for count in SEAMS.values()):
    raise ValueError('Exact original worker/request budget seams changed')
exec(compile(ast.fix_missing_locations(_tree), str(ORIGINAL_PATH), 'exec'), globals())
_source_pins = source_pins
_build = build


def source_pins():
    pins = _source_pins()
    for name in ('grpo31_current_diagnostic_actor_v1.py', 'grpo31_current_diagnostic_v1.py',
                 'grpo31_current_actor_900s_v2.py'):
        path = Path(__file__).with_name(name)
        pins[str(path.relative_to(d.ROOT))] = d.sha(path)
    # Required by the original frozen startup; separate PP3 admission still deferred.
    path = d.LAB / 'orchestration/resume_frozen_compactor_actor_parent_v1.py'
    pins[str(path.relative_to(d.ROOT))] = d.sha(path)
    return pins


def build(role, identity, port, authorized=False):
    d.require(role == 'actor', 'V2 actor-only')
    return _build(role, identity, port, authorized)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    worker(args.manifest.resolve())
