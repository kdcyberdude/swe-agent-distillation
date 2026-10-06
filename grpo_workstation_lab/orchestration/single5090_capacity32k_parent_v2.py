"""Fresh ID/port/GPU capacity probe with an explicit current-boot model receipt."""
import ast
import inspect
import re

import single5090_capacity32k_parent_v1 as _sealed_capacity

for _name, _value in _sealed_capacity.__dict__.items():
    if not _name.startswith('__'):
        globals()[_name] = _value

import single5090_capacity_numeric_v2 as numeric
import native_current_density_probe_v1 as proof

IDENT = UNIT = OUT = TMP = PORT = GPU = MODEL_SPEC = MODEL_RECEIPT = None
SITE = LAB / 'adapters/single5090_capacity_site_v2'
PACKET = LAB / 'reports/single5090_capacity32k_v2_CPU_candidate.json'
CURRENT_MODEL_RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'


class _Namespace(ast.NodeTransformer):
    def __init__(self):
        self.edits = {'port': 0, 'model_gate': 0, 'model_receipt': 0, 'leased_gpu': 0, 'environment_gpu': 0,
            'config_gpu': 0, 'HTTP_port': 0, 'observed_gpu': 0}

    def visit_Constant(self, node):
        if node.value == '8037' or (type(node.value) is int and node.value == 8037):
            self.edits['port'] += 1
            return ast.parse('str(PORT)' if type(node.value) is str else 'PORT', mode='eval').body
        if node.value == 'http://127.0.0.1:8037/v1/completions':
            self.edits['HTTP_port'] += 1
            return ast.parse("'http://127.0.0.1:' + str(PORT) + '/v1/completions'", mode='eval').body
        return node

    def visit_Call(self, node):
        if ast.unparse(node) == 'previous.model_identity()':
            self.edits['model_gate'] += 1
            return ast.parse('model_identity()', mode='eval').body
        if ast.unparse(node.func) == 'parent.request':
            assert ast.unparse(node.args[1]) == '[1]'
            node.args[1] = ast.parse('[GPU]', mode='eval').body
            self.edits['leased_gpu'] += 1
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        if ast.unparse(node) == 'previous.MODEL_RECEIPT':
            self.edits['model_receipt'] += 1
            return ast.Name(id='MODEL_RECEIPT', ctx=ast.Load())
        return self.generic_visit(node)

    def visit_keyword(self, node):
        if node.arg == 'CUDA_VISIBLE_DEVICES':
            assert ast.unparse(node.value) == "'1'"
            node.value = ast.parse('str(GPU)', mode='eval').body
            self.edits['environment_gpu'] += 1
        return self.generic_visit(node)

    def visit_Dict(self, node):
        for index, key in enumerate(node.keys):
            if isinstance(key, ast.Constant) and key.value == 'physical_gpu_indices':
                assert ast.unparse(node.values[index]) == '[1]'
                node.values[index] = ast.parse('[GPU]', mode='eval').body
                self.edits['config_gpu'] += 1
        return self.generic_visit(node)

    def visit_Compare(self, node):
        if ast.unparse(node) == "r['physical_gpu_index'] == 1":
            node.comparators[0] = ast.Name(id='GPU', ctx=ast.Load())
            self.edits['observed_gpu'] += 1
        return self.generic_visit(node)


_source_edits = {}
for _function in ('actor_argv', 'build', 'environment', 'worker', 'capacity_request'):
    _transform = _Namespace()
    _tree = _transform.visit(ast.parse(inspect.getsource(getattr(_sealed_capacity, _function))))
    exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
    _source_edits[_function] = {key: count for key, count in _transform.edits.items() if count}
assert _source_edits == {'actor_argv': {'port': 1},
    'build': {'port': 1, 'model_gate': 1, 'model_receipt': 1, 'leased_gpu': 1},
    'environment': {'environment_gpu': 1}, 'worker': {'model_gate': 1, 'config_gpu': 1},
    'capacity_request': {'model_gate': 2, 'HTTP_port': 1, 'observed_gpu': 1}}
_numeric_build, _numeric_worker, _numeric_request, _numeric_environment = build, worker, capacity_request, environment


def configure_namespace(identity, port, gpu, model_spec):
    global IDENT, UNIT, OUT, TMP, PORT, GPU, MODEL_SPEC, MODEL_RECEIPT
    assert type(identity) is str and re.fullmatch(r'SINGLE5090CAPACITY[A-Z0-9]{1,48}', identity)
    assert type(port) is int and 1024 <= port <= 65535
    assert type(gpu) is int and gpu in (0, 1, 5)
    assert set(model_spec) == {'path', 'sha256'} and Path(model_spec['path']).resolve() == CURRENT_MODEL_RECEIPT
    assert re.fullmatch('[0-9a-f]{64}', model_spec['sha256'])
    IDENT, PORT, GPU, MODEL_SPEC = identity, port, gpu, model_spec
    MODEL_RECEIPT = CURRENT_MODEL_RECEIPT
    UNIT, OUT = 'grpo-lab-' + identity.lower() + '.service', LAB / 'experiments' / identity
    TMP = Path('/tmp/sgc32kv2-' + hashlib.sha256(identity.encode()).hexdigest()[:16] + '-u' + str(os.getuid()))
    numeric.configure_namespace(identity, gpu)


def model_identity():
    assert MODEL_SPEC is not None
    return proof.checkpoint_gate(MODEL_SPEC)


def build():
    assert IDENT is not None
    manifest = _numeric_build()
    prior = LAB / 'reports/single5090_capacity32k_v1_CPU_candidate.json'
    assert sha(prior) == '80b4dadf10887c95976cfc89406ee3e7d7f03d459eea9a878b385902e9958fd0'
    parent.parent.verify_pins(load(prior)['source_sha256'])
    manifest['source_sha256'].update(load(prior)['source_sha256'])
    paths = (Path(_sealed_capacity.__file__), _sealed_capacity.SITE / 'sitecustomize.py', numeric._source,
        prior, Path(proof.__file__), LAB / 'tests/test_single5090_capacity32k_v2.py')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest.update(capacity_manifest_kind='single5090_current_boot_numeric_capacity_v2',
        current_checkpoint_full_hash_and_identity=MODEL_SPEC, private_TMP=str(TMP),
        kernel_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        numeric_source_namespace_edits=_source_edits,
        scope='One unchanged V1 numeric32760P+8T capacity request on one exact5090 UUID; no policy density/training claim.')
    return manifest


def environment(cache):
    env = _numeric_environment(cache)
    env['GRPO_SINGLE5090_CAPACITY_MANIFEST'] = str(OUT / 'manifest.json')
    return env


def worker(path):
    manifest = load(path)
    configure_namespace(manifest['id'], manifest['resource_request']['ports'][0],
        manifest['resource_request']['physical_gpu_indices'][0], manifest['current_checkpoint_full_hash_and_identity'])
    assert path.resolve() == OUT / 'manifest.json' and manifest['private_TMP'] == str(TMP)
    assert manifest['source_sha256'].get(str(PACKET.relative_to(ROOT))) == sha(PACKET)
    assert load(PACKET)['CPU_checks_passed'] == 6 and load(PACKET)['CUDA_initialized'] is False
    rebuilt = build()
    assert all(manifest[key] == value for key, value in rebuilt.items() if key != 'source_sha256')
    _numeric_worker(path)


def capacity_request():
    manifest = load(OUT / 'manifest.json')
    assert manifest['current_checkpoint_full_hash_and_identity'] == MODEL_SPEC and manifest['kernel_boot_id'] == model_identity()['boot_id']
    rebuilt = build()
    assert all(manifest[key] == value for key, value in rebuilt.items() if key != 'source_sha256')
    _numeric_request()
    result = load(OUT / 'capacity_result.json')
    owner = result['actor_owner']
    current = ownership.identity(ownership.Ops(), UNIT, owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    assert all(current[key] == owner[key] for key in ('main_pid', 'main_start_ticks', 'control_group'))
    text = subprocess.check_output(['systemctl', '--user', 'show', UNIT, '-p', 'MemoryPeak', '-p', 'MemoryMax',
        '-p', 'MemorySwapMax', '-p', 'InvocationID'], text=True, timeout=8)
    properties = dict(line.split('=', 1) for line in text.splitlines() if '=' in line)
    assert properties.pop('InvocationID') == owner['invocation_id']
    properties = {key: int(value) for key, value in properties.items()}
    assert properties['MemoryMax'] == 64 * 2**30 and properties['MemorySwapMax'] == 0 and properties['MemoryPeak'] > 0
    ownership.create(OUT / 'root_actual_host_highwater_v1.json', {
        'kind': 'single5090_capacity_actual_host_highwater_v1', 'root_authorized_once': True,
        'actual_capacity': {'path': str(OUT / 'capacity_result.json'), 'sha256': sha(OUT / 'capacity_result.json')},
        'original_owner': owner, 'kernel_boot_id': manifest['kernel_boot_id'], 'actual_properties': properties,
        'full32768_capacity_request_complete': True, 'scope': 'actual_capacity_owner_cgroup_MemoryPeak',
        'policy_density_qualified': False, 'actual_training_qualified': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id'); parser.add_argument('--port', type=int); parser.add_argument('--gpu', type=int)
    parser.add_argument('--model-receipt', type=Path); parser.add_argument('--model-receipt-sha')
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--worker', action='store_true'); parser.add_argument('--manifest', type=Path)
    parser.add_argument('--capacity-request', action='store_true')
    args = parser.parse_args()
    if args.worker:
        assert not args.execute and not args.capacity_request and args.manifest
        assert not any((args.id, args.port, args.gpu is not None, args.model_receipt, args.model_receipt_sha, args.packet_sha))
        worker(args.manifest); return
    assert args.manifest is None
    if args.id is None and not args.execute and not args.capacity_request:
        assert not any((args.port, args.gpu is not None, args.model_receipt, args.model_receipt_sha))
        print(json.dumps({'status': 'CPU_source_only_current_boot_receipt3_and_namespace_required',
            'required_arguments': ['--id', '--port', '--gpu', '--model-receipt', '--model-receipt-sha'],
            'GPU_actions': 0, 'HTTP_requests': 0, 'policy_density_qualified': False})); return
    assert args.model_receipt
    configure_namespace(args.id, args.port, args.gpu, {'path': str(args.model_receipt.resolve(strict=True)), 'sha256': args.model_receipt_sha})
    if args.capacity_request:
        assert not args.execute and args.packet_sha == sha(PACKET)
        capacity_request(); return
    manifest = build()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': IDENT, 'actor_argv': manifest['actor_argv'],
            'resource_request': manifest['resource_request'], 'current_model_receipt': MODEL_SPEC,
            'GPU_actions': 0, 'HTTP_requests': 0})); return
    assert args.packet_sha == sha(PACKET)
    packet = load(PACKET); assert packet['CPU_checks_passed'] == 6 and packet['CUDA_initialized'] is False
    parent.parent.verify_pins(packet['source_sha256'])
    manifest['source_sha256'].update(packet['source_sha256'])
    manifest['source_sha256'][str(PACKET.relative_to(ROOT))] = sha(PACKET)
    resources = parent.resource_preflight([manifest])
    assert not TMP.exists() and not TMP.is_symlink()
    allowed = [manifest['command'][2:], manifest['actor_argv'],
        [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = parent.launch(manifest, manifest['source_sha256'], resources, allowed=allowed)
    print(json.dumps({'launched': IDENT, 'original_owner': owner, 'resources': resources}), flush=True)


if __name__ == '__main__': main()
