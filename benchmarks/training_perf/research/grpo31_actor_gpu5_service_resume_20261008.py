"""Original PP1 worker and requests, routed to physicalGPU5 with bounded caps."""
import ast
import hashlib
from pathlib import Path

ORIGINAL_PATH = Path(__file__).with_name('grpo31_current_diagnostic_actor_v1.py')
ORIGINAL_SHA = 'a8755846a535bbfde0dfc0f24fa58b9cd5f34077d95f08827d9cdc1151c84890'
raw = ORIGINAL_PATH.read_bytes()
if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Frozen PP1 service source changed')
_tree = ast.parse(raw)
_tree.body = [node for node in _tree.body if not isinstance(node, ast.If)]
SEAMS = dict(core=0, site=0, service=0, capacity_http=0, short_http=0, stop=0,
             GPU_build=0, GPU_observations=0, raw_request=0, raw_response=0, raw_transport=0)
for node in ast.walk(_tree):
    if isinstance(node, ast.Import) and len(node.names) == 1 and node.names[0].name == 'grpo31_current_diagnostic_v1':
        node.names[0].name = 'grpo31_actor_gpu5_core_resume_20261008'; SEAMS['core'] += 1
    if isinstance(node, ast.Constant):
        if node.value == 'grpo31_current_diagnostic_site_v1':
            node.value = 'grpo31_actor_gpu5_site_resume_20261008'; SEAMS['site'] += 1
        elif node.value == 4500: node.value = 840; SEAMS['service'] += 1
        elif node.value == 3000: node.value = 520; SEAMS['capacity_http'] += 1
        elif node.value == 180: node.value = 35; SEAMS['short_http'] += 1
    if isinstance(node, ast.keyword) and node.arg == 'timeout_stop_seconds':
        if ast.literal_eval(node.value) != 90: raise ValueError('Frozen stop cap changed')
        node.value = ast.Constant(20); SEAMS['stop'] += 1
for index, node in enumerate(_tree.body):
    if not isinstance(node, ast.FunctionDef): continue
    text = ast.unparse(node)
    for name, old, new in (
        ('GPU_build', "indices = [0] if role == 'actor' else [2, 3, 4]", "indices = [5] if role == 'actor' else [2, 3, 4]"),
        ('GPU_observations', "row['physical_gpu_index'] == 0", "row['physical_gpu_index'] == 5")):
        if old in text:
            if text.count(old) != 1: raise ValueError('Exact physical mapping seam changed')
            text = text.replace(old, new, 1); SEAMS[name] += 1
    _tree.body[index] = ast.parse(text).body[0]
_request = next(node for node in _tree.body if isinstance(node, ast.FunctionDef) and node.name == 'request')
for index, node in reversed(list(enumerate(_request.body))):
    text = ast.unparse(node)
    if text == "d.write(out / 'request.json', body)":
        _request.body[index + 1:index + 1] = ast.parse("with (out / 'request-body.raw.json').open('xb') as stream:\n    stream.write(json.dumps(body).encode())").body
        SEAMS['raw_request'] += 1
    elif text == 'value = json.loads(raw)':
        _request.body[index:index] = ast.parse("with (out / 'response-body.raw.json').open('xb') as stream:\n    stream.write(raw)").body
        SEAMS['raw_response'] += 1
    elif text == "d.write(out / 'transport.json', transport)":
        _request.body[index:index] = ast.parse("transport.update(raw_request_body_sha256=d.sha(out / 'request-body.raw.json'), raw_response_body_sha256=d.sha(out / 'response-body.raw.json'))").body
        SEAMS['raw_transport'] += 1
if any(count != 1 for count in SEAMS.values()):
    raise ValueError('Exact original worker/request seams changed')
exec(compile(ast.fix_missing_locations(_tree), str(ORIGINAL_PATH), 'exec'), globals())
_source_pins = source_pins
_build = build


def source_pins():
    pins = _source_pins()
    for name in ('grpo31_current_diagnostic_actor_v1.py', 'grpo31_current_diagnostic_v1.py',
                 'grpo31_current_actor_900s_v2.py', 'grpo31_actor_gpu5_phase_resume_20261008.py'):
        path = Path(__file__).with_name(name)
        pins[str(path.relative_to(d.ROOT))] = d.sha(path)
    path = d.LAB / 'orchestration/resume_frozen_compactor_actor_parent_v1.py'
    pins[str(path.relative_to(d.ROOT))] = d.sha(path)
    return pins


def build(role, identity, port, authorized=False):
    d.require(role == 'actor', 'GPU5 source packet is actor-only')
    return _build(role, identity, port, authorized)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    worker(args.manifest.resolve())
