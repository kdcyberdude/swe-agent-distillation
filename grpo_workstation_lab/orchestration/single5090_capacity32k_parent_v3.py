"""ROOT-only balanced16384P+16384T PP1 capacity successor; V2 immutable."""
import ast
import inspect
from types import FunctionType

import single5090_capacity32k_parent_v2 as _prior

for _name, _value in _prior.__dict__.items():
    if not _name.startswith('__'):
        if isinstance(_value, FunctionType) and _value.__globals__ is _prior.__dict__:
            _value = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        globals()[_name] = _value

import single5090_capacity_numeric_v3 as numeric

SITE = LAB / 'adapters/single5090_capacity_site_v3'
PACKET = LAB / 'reports/single5090_capacity32k_v3_balanced_CPU_candidate.json'
_namespace_build, _namespace_worker = build, worker

_request_tree = _prior._Namespace().visit(ast.parse(inspect.getsource(_prior._sealed_capacity.capacity_request)))
_http_timeout_edits = 0
for _node in ast.walk(_request_tree):
    if isinstance(_node, ast.keyword) and _node.arg == 'timeout' and isinstance(_node.value, ast.Constant) and _node.value.value == 300:
        _node.value.value = 3000
        _http_timeout_edits += 1
assert _http_timeout_edits == 1
_request_tree.body[0].name = '_numeric_request'
exec(compile(ast.fix_missing_locations(_request_tree), __file__, 'exec'), globals())


def configure_namespace(identity, port, gpu, model_spec):
    global IDENT, UNIT, OUT, TMP, PORT, GPU, MODEL_SPEC, MODEL_RECEIPT
    assert type(identity) is str and re.fullmatch(r'SINGLE5090CAPACITYBALANCED[A-Z0-9]{1,40}', identity)
    assert type(port) is int and 1024 <= port <= 65535
    assert type(gpu) is int and gpu in (0, 1, 5)
    assert set(model_spec) == {'path', 'sha256'} and Path(model_spec['path']).resolve() == CURRENT_MODEL_RECEIPT
    assert re.fullmatch('[0-9a-f]{64}', model_spec['sha256'])
    IDENT, PORT, GPU, MODEL_SPEC = identity, port, gpu, model_spec
    MODEL_RECEIPT = CURRENT_MODEL_RECEIPT
    UNIT, OUT = 'grpo-lab-' + identity.lower() + '.service', LAB / 'experiments' / identity
    TMP = Path('/tmp/sgc32kv3-' + hashlib.sha256(identity.encode()).hexdigest()[:16] + '-u' + str(os.getuid()))
    numeric.configure_namespace(identity, gpu)


def build():
    manifest = _namespace_build()
    prior_packet = LAB / 'reports/single5090_capacity32k_v2_CPU_candidate.json'
    assert sha(prior_packet) == '633ff94bf0ebd2684a49736aaaef6018a872f48202b3209b9d67e319056f45af'
    parent.parent.verify_pins(load(prior_packet)['source_sha256'])
    manifest['source_sha256'].update(load(prior_packet)['source_sha256'])
    paths = (Path(_prior.__file__), Path(numeric._prior.__file__), _prior.SITE / 'sitecustomize.py', prior_packet,
             LAB / 'tests/test_single5090_capacity32k_v3.py')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest['resource_request']['timeout_seconds'] = 3600
    manifest.update(capacity_manifest_kind='single5090_current_boot_balanced_capacity_v3',
        scope='One synthetic16384P+16384T balanced capacity request; ignoreEOS forced length, no density/training proof.',
        capacity_lengths={'prompt': 16384, 'completion': 16384, 'combined': 32768},
        capacity_only_forced_length={'ignore_eos': True, 'numeric_record_limit': 16640,
            'HTTP_timeout_seconds': 3000, 'owner_timeout_seconds': 3600},
        necessary_bound_deltas={'numeric_records': [256,16640], 'HTTP_timeout_seconds': [300,3000],
            'owner_timeout_seconds': [900,3600]})
    return manifest


def worker(path):
    manifest = load(path)
    assert manifest['capacity_manifest_kind'] == 'single5090_current_boot_balanced_capacity_v3'
    _namespace_worker(path)


if __name__ == '__main__': main()
