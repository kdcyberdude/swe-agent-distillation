"""Source-bound original 31B serving diagnostic; no optimizer or launch API."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / 'grpo_workstation_lab'
ADAPTERS = LAB / 'adapters'
MODEL = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
BASE_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
ACTOR_KIND = 'single5090_current31b_diagnostic_actor_v1'
SCHEMA = 'grpo31_current_serving_diagnostic_v1'
PLAN = Path(__file__).with_name('grpo31-current-serving-diagnostic-v1-plan.json')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def stat_identity(path):
    s = Path(path).stat()
    return dict(device=s.st_dev, inode=s.st_ino, size=s.st_size, mtime_ns=s.st_mtime_ns)


def model_witness(checkpoint, retained):
    """Read metadata only; the retained 23GB payload hash is not recomputed."""
    row = read(retained)
    require(row['status'] == 'pass' and row['original_full_hash_matches'] is True
        and row['sha256'] == BASE_SHA and Path(row['model_path']).resolve() == Path(checkpoint).resolve(),
        'Retained full checkpoint hash/identity required')
    identity = stat_identity(checkpoint)
    require(identity == row['current_file_identity'], 'Checkpoint changed since retained full hash')
    with Path(checkpoint).open('rb') as stream:
        length_raw = stream.read(8)
        require(len(length_raw) == 8, 'Safetensors header length missing')
        length = struct.unpack('<Q', length_raw)[0]
        require(0 < length <= 8 * 1024**2, 'Bounded checkpoint header required')
        header = stream.read(length)
    require(len(header) == length and isinstance(json.loads(header), dict)
        and stat_identity(checkpoint) == identity, 'Checkpoint/header changed while observing')
    return dict(schema='grpo31_current_model_stat_header_witness_v1', checkpoint=str(Path(checkpoint).resolve()),
        retained_full_sha256=BASE_SHA, retained_receipt_path=str(Path(retained).resolve()),
        retained_receipt_sha256=sha(retained), retained_receipt_boot_id=row['boot_id'],
        current_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), current_file_identity=identity,
        current_header_sha256=hashlib.sha256(header).hexdigest(), header_bytes_read=8 + length,
        payload_bytes_read=0, full_payload_rehashed=False,
        identity_basis='retained full hash + unchanged stat + newly observed header; not a fresh payload hash')


def derive_function(path, name, namespace):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    require(len(nodes) == 1, 'One exact source function required: ' + name)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def recipe(role, identity, port):
    """Execute only original argv functions, without importing their parents."""
    require(role in ('actor', 'compactor') and type(port) is int and 1024 <= port <= 65535, 'Role/port')
    if role == 'actor':
        ns = dict(ROOT=ROOT, MODEL=MODEL, IDENT=identity, PORT=port)
        fn = derive_function(LAB / 'orchestration/single5090_native_policy_actor_parent_v1.py', 'actor_argv', ns)
        return fn({'policy_version': 'base'})
    fn = derive_function(LAB / 'orchestration/resume_acting_actor_parent_v2.py', 'actor_argv',
                         dict(ROOT=ROOT, MODEL=MODEL))
    values = fn()
    require(values.count('8032') == 1, 'Original PP3 port boundary changed')
    values[values.index('--port') + 1] = str(port)
    return values


def preflight(path, role=None, runtime=False):
    path = Path(path).resolve()
    m = read(path)
    role = role or m['diagnostic_role']
    require(m['diagnostic_schema'] == SCHEMA and m['diagnostic_role'] == role
        and m['optimizer_admission'] is False and m['root_authorized_once'] is True
        and m['GPU_input_layout'] == 'none' and m['policy_version'] == 'base', 'Explicit original BASE diagnostic only')
    prefix = 'RESUMHEADPP1' if role == 'actor' else 'RESUMFROZEN'
    require(re.fullmatch(prefix + '[A-Z0-9]{1,48}', m['id'])
        and path == LAB / 'experiments' / m['id'] / 'manifest.json'
        and m['unit'] == 'grpo-lab-' + m['id'].lower() + '.service', 'Fresh exact service namespace')
    plan = m['current_diagnostic_packet']
    require(Path(plan['path']).resolve() == PLAN and sha(PLAN) == plan['sha256'], 'Sealed new diagnostic packet')
    packet = read(PLAN)
    require(packet['schema'] == 'grpo31_current_serving_diagnostic_plan_v1'
        and packet['diagnostic_only'] is True and packet['GPU_input_layout'] == 'none'
        and all(m['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Complete reviewed current source packet; failed layout not selected')
    for name, digest in m['source_sha256'].items():
        require(sha(ROOT / name) == digest, 'Current source changed: ' + name)
    require(m['model_witness'] == model_witness(MODEL / 'model.safetensors',
        m['model_witness']['retained_receipt_path']), 'Current metadata/boot witness changed')
    req = m['resource_request']
    indices = [0] if role == 'actor' else [2, 3, 4]
    inventory = read(LAB / 'inventory/hardware.json')['gpus']
    require(req['physical_gpu_indices'] == indices and req['gpu_uuids'] == [inventory[i]['uuid'] for i in indices]
        and req['host_ram_peak_gib_estimate'] == 64 and req['cpu_threads'] == 8
        and req['docker_slots'] == 0 and req['per_gpu_reserve_gib'] == 2
        and req['timeout_seconds'] == (4500 if role == 'actor' else 900)
        and m['actor_argv'] == recipe(role, m['id'], req['ports'][0]), 'Original recipe/owned GPU resources')
    require(m['actor_manifest_kind'] == (ACTOR_KIND if role == 'actor' else 'resum_frozen_compactor_actor_v1'),
            'Explicit diagnostic actor or unchanged frozen compactor')
    if runtime:
        require(os.environ.get('INVOCATION_ID') and m['unit'] in Path('/proc/self/cgroup').read_text(),
                'Actual owned service/cgroup required')
    return m


def model_metadata_gate(spec, manifest):
    """Explicit new identity basis, not an old full-hash receipt relabeling."""
    expected = Path(manifest).parent / 'current_model_stat_header_witness.json'
    require(Path(spec['path']).resolve() == expected and sha(expected) == spec['sha256'], 'Actual new metadata witness')
    row = read(expected)
    require(row == read(manifest)['model_witness'] == model_witness(MODEL / 'model.safetensors',
        row['retained_receipt_path']) and row['full_payload_rehashed'] is False and row['payload_bytes_read'] == 0,
        'New current stat/header/boot with unchanged retained full-hash identity')
    # These two aliases are consumed by original selected-resident comparisons.
    # The evidence retains the new schema and explicit no-rehash distinction.
    return dict(row, boot_id=row['current_boot_id'], sha256=row['retained_full_sha256'])


def actor_startup_tree():
    """Only new diagnostic authority/receipt seam replaces old capacity gate."""
    source = ADAPTERS / 'single5090_native_policy_site_v1/sitecustomize.py'
    tree = ast.parse(source.read_text())
    counts = dict(kind=0, admission=0, receipt_key=0, receipt_value=0, numeric=0)
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and n.value == 'single5090_native_current_head_actor_v1':
            n.value = ACTOR_KIND; counts['kind'] += 1
        if isinstance(n, ast.Constant) and n.value == 'actual_single5090_capacity_sha256':
            n.value = 'current_diagnostic_packet_sha256'; counts['receipt_key'] += 1
        if isinstance(n, ast.Subscript) and ast.unparse(n) == "manifest['actual_single5090_capacity']['sha256']":
            n.value = ast.parse("manifest['current_diagnostic_packet']", mode='eval').body
            counts['receipt_value'] += 1
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'geometry.capacity_gate':
            n.value = ast.parse("diagnostic.preflight(manifest_path, 'actor', runtime=True)", mode='eval').body
            counts['admission'] += 1
    block = tree.body[-1].body[0].body
    for i, n in enumerate(block):
        if isinstance(n, ast.Expr) and ast.unparse(n) == 'activate()':
            block.insert(i + 1, ast.parse('diagnostic.install_numeric(manifest_path)').body[0]); counts['numeric'] += 1
            break
    require(counts == dict.fromkeys(counts, 1), 'Exact original actor startup seams')
    return ast.fix_missing_locations(tree), source, counts


def install_numeric(path):
    """Observe the original balanced allocator reserve on the pinned overlay."""
    import importlib.abc
    import sys
    from types import FunctionType
    import single5090_capacity_numeric_v3 as prior
    m = preflight(path, 'actor', runtime=True)
    ns = dict(prior.__dict__, OUT=Path(path).parent, UNIT=m['unit'], GPU=0, _sequence=0)
    for name, value in prior.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is prior.__dict__:
            ns[name] = FunctionType(value.__code__, ns, value.__name__, value.__defaults__, value.__closure__)
    class Loader(importlib.abc.Loader):
        def __init__(self, original): self.original = original
        def create_module(self, spec): return self.original.create_module(spec)
        def exec_module(self, module):
            self.original.exec_module(module)
            ns['patch_runner'](module)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != prior.TARGET: return None
            for finder in sys.meta_path:
                if finder is self: continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    require(Path(spec.origin).resolve() == ADAPTERS / 'vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py',
                            'Numeric observer must wrap exact original pinned capture overlay')
                    spec.loader = Loader(spec.loader)
                    return spec
            raise ValueError('Pinned capture overlay missing')
    require(prior.TARGET not in sys.modules, 'Numeric observer installed before runner import')
    sys.meta_path.insert(0, Finder())


def balanced_gate(spec, manifest):
    import sys
    sys.path.insert(0, str(ADAPTERS))
    import single5090_capacity_numeric_v3 as numeric
    row = read(spec['path'])
    m = read(manifest)
    require(sha(spec['path']) == spec['sha256'] and row['schema'] == 'grpo31_current_balanced_capacity_result_v1'
        and row['status'] == 'actual_current31b_balanced_capacity_pass'
        and (row['input_tokens'], row['output_tokens'], row['combined_tokens']) == (16384, 16384, 32768)
        and row['manifest_sha256'] == sha(manifest) and row['boot_id'] == m['model_witness']['current_boot_id']
        and row['min_peak_free_bound_bytes'] >= 2 * 2**30 and row['optimizer_admission'] is False
        and row['policy_density_qualified'] is False, 'Actual current balanced capacity, separate from density')
    for name, digest in row['evidence_sha256'].items():
        require(sha(name) == digest, 'Retained balanced evidence changed')
    out = Path(spec['path']).parent
    files = [out / name for name in ('request.json', 'response.json', 'transport.json', 'numeric-memory-snapshot.json')]
    require(set(row['evidence_sha256']) == {str(p) for p in files}, 'All four raw balanced witnesses required')
    body, response, transport, observations = (read(p) for p in files)
    require(body == numeric.request_body(), 'Unchanged original balanced capacity request')
    actual = numeric.verify_response(response, body)
    require(all(row[key] == value for key, value in actual.items()) and observations, 'Raw exact capacity result')
    resident = next(r for r in observations if r['phase'] == 'load_model')
    minimum = min(r['conservative_free_at_peak_reserved_bytes'] for r in observations)
    require(row['resident'] == resident and row['min_peak_free_bound_bytes'] == minimum
        and minimum >= 2 * 2**30 and row['owner'] == transport['owner']
        and transport['status'] == 200 and transport['manifest_sha256'] == row['manifest_sha256']
        and all(r['sequence'] == i and r['resident_pid'] == resident['resident_pid']
            and r['invocation_id'] == row['owner']['invocation_id'] and r['physical_gpu_index'] == 0
            and r['visible_cuda_device'] == 0 and r['reserve_bytes'] == 2 * 2**30
            for i, r in enumerate(observations))
        and (resident['text_start_layer'], resident['text_end_layer'], resident['layer_count'],
             resident['loaded_lora_adapter_ids']) == (0, 60, 60, [])
        and any(r['phase'] == 'execute_model' for r in observations)
        and row['actual_GPU_mapping'][0].strip() == m['resource_request']['gpu_uuids'][0]
        and int(row['actual_GPU_mapping'][1]) == resident['resident_pid'], 'Recomputed actual allocator/owner/UUID ledger')
    return row


def verify_call(binding, case, http_spec, capacity_spec):
    """Preserve original raw all-action proof; replace capacity/source namespace only."""
    import sys
    from types import FunctionType, SimpleNamespace
    sys.path.insert(0, str(ADAPTERS))
    import single5090_native_policy_verify_v1 as original
    manifest = Path(binding['acting']['artifact_root']) / 'manifest.json'
    preflight(manifest, 'actor')
    ns = dict(original.__dict__, diagnostic=sys.modules[__name__], diagnostic_capacity_spec=capacity_spec)
    base = original._verify_base
    isolated_source = SimpleNamespace(**{**base.__globals__['source'].__dict__,
        'checkpoint_gate': lambda spec: model_metadata_gate(spec, manifest)})
    ns['_verify_base'] = FunctionType(base.__code__, {**base.__globals__, 'source': isolated_source},
        base.__name__, base.__defaults__, base.__closure__)
    tree = ast.parse((ADAPTERS / 'single5090_native_policy_verify_v1.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_call')
    changes = dict(kind=0, capacity=0, key=0, value=0)
    for n in ast.walk(fn):
        if isinstance(n, ast.Constant) and n.value == 'single5090_native_current_head_actor_v1':
            n.value = ACTOR_KIND; changes['kind'] += 1
        if isinstance(n, ast.Constant) and n.value == 'actual_single5090_capacity_sha256':
            n.value = 'current_diagnostic_packet_sha256'; changes['key'] += 1
        if isinstance(n, ast.Subscript) and ast.unparse(n) == "manifest['actual_single5090_capacity']['sha256']":
            n.value = ast.parse("manifest['current_diagnostic_packet']", mode='eval').body; changes['value'] += 1
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'geometry.capacity_gate':
            n.value = ast.parse("diagnostic.balanced_gate(diagnostic_capacity_spec, artifact / 'manifest.json')", mode='eval').body
            changes['capacity'] += 1
    require(changes == dict.fromkeys(changes, 1), 'Only explicit capacity/diagnostic namespace changed in verifier')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), __file__, 'exec'), ns)
    result = ns['verify_call'](binding, case, http_spec)
    return dict(result, diagnostic_schema=SCHEMA, optimizer_admission=False,
        current_model_identity_basis='retained full hash + unchanged stat + current header/boot, not new payload hash',
        original_density_thresholds_unchanged=True)
