"""Held, create-only private startup assembly; no service launch or launch admission."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'grpo31-private-actor-megakernel-startup-resume-20261011-'
LAB = ROOT / 'grpo_workstation_lab'
ADAPTERS = LAB / 'adapters'
DIAGNOSTIC = HERE / 'grpo31_current_diagnostic_v1.py'
ACTOR = HERE / 'grpo31_current_diagnostic_actor_v1.py'
ACTIVATION = ADAPTERS / 'vllm30_v2_activation_v5.py'
ROUTE = HERE / 'grpo31-resident-decode-calibration-resume-20261011-startup-route-v1.py'
PREPARATION = HERE / (PREFIX + 'preparation-v1.json')
WORKER = HERE / (PREFIX + 'worker-v1.py')
SITE = HERE / (PREFIX + 'site-v1.py')
TARGET = 'vllm.v1.worker.gpu.model_runner'
ENV = 'GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST'
PINS = {
    str(DIAGNOSTIC): '3fb2c9d332eac0c47f7c78d6762d558cb6f344298e88ff4beb7bb02c3f746a2a',
    str(ACTOR): 'a8755846a535bbfde0dfc0f24fa58b9cd5f34077d95f08827d9cdc1151c84890',
    str(ACTIVATION): '83882b89ea99a21f9aefc3abb5738b95868de670588d184368c6ae8b733f0503',
    str(ROUTE): '4653314bdb09af1062f6c70b964ffca5b37e9b8cefc857d3bd63a686cd36d77a',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source(path):
    path = Path(path)
    raw = path.read_bytes()
    require(len(raw) <= 1024**2 and sha(raw) == PINS[str(path)], 'Frozen provider source: ' + str(path))
    return raw


def record(spec, cap=1024**2):
    path = Path(spec['path'])
    require(path.is_absolute() and path.resolve() == path and path.is_file() and not path.is_symlink()
            and 0 < path.stat().st_size <= cap and path.stat().st_size == spec['bytes'], 'Canonical bounded record')
    raw = path.read_bytes()
    require(len(raw) == spec['bytes'] and sha(raw) == spec['sha256'], 'Exact metadata record SHA')
    value = json.loads(raw)
    require(isinstance(value, dict), 'Metadata object')
    return value


def route():
    module = ModuleType('_private_actor_startup_route')
    module.__file__ = str(ROUTE)
    exec(compile(source(ROUTE), str(ROUTE), 'exec'), module.__dict__)
    return module


def diagnostic(packet):
    # New root-owned packet path, same complete original preflight/model/recipe body.
    module = ModuleType('_private_actor_diagnostic')
    module.__file__ = str(DIAGNOSTIC)
    exec(compile(source(DIAGNOSTIC), str(DIAGNOSTIC), 'exec'), module.__dict__)
    module.PLAN = Path(packet['path'])
    return module


def admission(spec):
    plan = record(spec, 65536)
    require(plan['schema'] == 'grpo31_resident_decode_startup_admission_v1'
            and plan['root_authorized_once'] is True and plan['diagnostic_only'] is True
            and plan['policy_version'] == 'base' and plan['selected_layer'] == 5
            and plan['root_lifecycle_admitted'] is True, 'Root startup-only authority')
    require(plan['private_preparation']['path'] == str(PREPARATION), 'Exact private preparation')
    prep = record(plan['private_preparation'])
    require(prep['schema'] == 'grpo31_private_actor_startup_preparation_v1'
            and prep['source_proof_passed'] is True and prep['dispatch_ready'] is False,
            'Held source preparation is not runtime authority')
    require(plan['root_runtime_limits'] == prep['future_root_resource_envelope'], 'Explicit external parent limits')
    original = record(plan['original_diagnostic_packet'])
    require(original['schema'] == 'grpo31_current_serving_diagnostic_plan_v1'
            and original['diagnostic_only'] is True and original['GPU_input_layout'] == 'none',
            'Current original diagnostic authority, no failed layout')
    return plan, prep


def manifest_gate(path, runtime=False):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
            and path.stat().st_size <= 1024**2, 'Exact absolute startup manifest')
    manifest = json.loads(path.read_bytes())
    private = manifest['private_actor_startup']
    plan, prep = admission(private['admission'])
    d = diagnostic(plan['original_diagnostic_packet'])
    original = d.preflight(path, 'actor', runtime=runtime)
    require(original == manifest and plan['actor_manifest_path'] == str(path)
            and private['schema'] == 'grpo31_private_actor_startup_manifest_extension_v1'
            and manifest['current_diagnostic_packet'] == {
                'path': plan['original_diagnostic_packet']['path'], 'sha256': plan['original_diagnostic_packet']['sha256']}
            and private['preparation'] == plan['private_preparation']
            and private['site_source'] == prep['packet']['site-v1.py']
            and private['generated_site_path'] == str(path.parent / 'private-startup-site/sitecustomize.py')
            and private['startup_export_directory'] == str(path.parent / 'startup')
            and manifest['command'] == worker_command(path)
            and manifest['diagnostic_role'] == 'actor' and manifest['policy_version'] == 'base',
            'Complete unchanged BASE actor plus private startup extension')
    require(all(manifest['source_sha256'].get(name) == digest for name, digest in prep['source_sha256'].items())
            and manifest['source_sha256'].get(str(PREPARATION.relative_to(ROOT))) == plan['private_preparation']['sha256'],
            'Full private source/manifest closure')
    return manifest, d


def worker_command(path):
    return ['/usr/bin/env', '--chdir=' + str(ROOT), str(ROOT / 'benchmarks/.venv/bin/python'),
            str(WORKER), '--worker', '--manifest', str(path)]


def build(admission_spec):
    """Future root only: calls original build, including its actual model-header gate."""
    plan, prep = admission(admission_spec)
    path = Path(plan['actor_manifest_path'])
    require(path == LAB / 'experiments' / path.parent.name / 'manifest.json', 'Original fresh artifact namespace')
    d = diagnostic(plan['original_diagnostic_packet'])
    tree = ast.parse(source(ACTOR))
    tree.body = [n for n in tree.body if not (isinstance(n, ast.Import) and any(a.name == 'grpo31_current_diagnostic_v1' for a in n.names))]
    namespace = dict(__name__='_private_original_actor_builder', __file__=str(ACTOR), d=d)
    exec(compile(tree, str(ACTOR), 'exec'), namespace)
    m = namespace['build']('actor', path.parent.name, plan['port'], authorized=True)
    m['source_sha256'].update(prep['source_sha256'])
    m['source_sha256'][str(PREPARATION.relative_to(ROOT))] = plan['private_preparation']['sha256']
    m['source_sha256'][str(Path(plan['original_diagnostic_packet']['path']).relative_to(ROOT))] = plan['original_diagnostic_packet']['sha256']
    m['command'] = worker_command(path)
    m['private_actor_startup'] = dict(schema='grpo31_private_actor_startup_manifest_extension_v1',
        admission=admission_spec, preparation=plan['private_preparation'], site_source=prep['packet']['site-v1.py'],
        generated_site_path=str(path.parent / 'private-startup-site/sitecustomize.py'),
        startup_export_directory=str(path.parent / 'startup'))
    return m


def activation_tree():
    original = ast.parse(source(ACTIVATION))
    tree = copy.deepcopy(original)
    loader = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == '_PinnedLoader')
    get_code = next(n for n in loader.body if isinstance(n, ast.FunctionDef) and n.name == 'get_code')
    branch = ast.parse("if fullname == _private_target:\n    return compile(_private_runner_tree(), self.path, 'exec')").body[0]
    get_code.body.insert(len(get_code.body) - 1, branch)
    execute = next(n for n in loader.body if isinstance(n, ast.FunctionDef) and n.name == '_exec_pinned')
    index = next(i for i, n in enumerate(execute.body) if ast.unparse(n) == 'super().exec_module(module)')
    binding = ast.parse("if name == _private_target:\n    module.__dict__['_resident_decode_startup_witness'] = _private_export").body[0]
    execute.body.insert(index, binding)
    receipt = next(n for n in ast.walk(execute) if isinstance(n, ast.Dict))
    receipt.keys.append(ast.Constant('private_compiled_source_transform'))
    receipt.values.append(ast.parse('_private_provenance(name)', mode='eval').body)
    inverse = copy.deepcopy(tree)
    inv_loader = next(n for n in inverse.body if isinstance(n, ast.ClassDef) and n.name == '_PinnedLoader')
    for fn in inv_loader.body:
        if isinstance(fn, ast.FunctionDef):
            fn.body = [n for n in fn.body if ast.unparse(n) not in (ast.unparse(branch), ast.unparse(binding))]
            for n in ast.walk(fn):
                if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == 'private_compiled_source_transform' for k in n.keys):
                    i = next(i for i, k in enumerate(n.keys) if isinstance(k, ast.Constant) and k.value == 'private_compiled_source_transform')
                    n.keys.pop(i); n.values.pop(i)
    require(ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False), 'Whole activation inverse')
    return ast.fix_missing_locations(tree)


def provenance(name):
    if name != TARGET:
        return None
    r = route()
    return dict(original_staged_runner_sha256=r.RUNNER_SHA, companion_route_sha256=PINS[str(ROUTE)],
                compiled_AST_sha256=sha(ast.dump(r.private_runner_tree(), include_attributes=False).encode()),
                native_runner_inverse_verified=True, transformation='one metadata call after original resident hook')


def export_startup(runner):
    r = route()
    result = r.startup_witness(runner)
    if result is None:
        return None
    path = Path(os.environ[ENV])
    manifest, _ = manifest_gate(path, runtime=True)
    directory = path.parent / 'startup'
    info = directory.lstat()
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
            and info.st_uid == os.getuid() and not directory.is_symlink(), 'Exact private startup directory')
    result['private_startup_binding'] = dict(manifest_path=str(path), manifest_sha256=sha(path.read_bytes()),
        admission=manifest['private_actor_startup']['admission'], source_transform=provenance(TARGET),
        original_actor_argv=manifest['actor_argv'], actual_GPU_UUID_owner_join_verified=False)
    raw = (json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    require(len(raw) <= 65536, 'Startup export at most64KiB')
    output = directory / ('resident-decode-startup-' + str(result['pid']) + '-' + result['boot_id'] + '.json')
    fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    except BaseException:
        # Retain any partial file; no retry or deletion of diagnostic evidence.
        raise
    return dict(result, exported_path=str(output), exported_sha256=sha(raw), exported_bytes=len(raw))


def private_activate():
    namespace = dict(__file__=str(ACTIVATION), __name__='_private_actor_activation',
                     _private_target=TARGET, _private_runner_tree=route().private_runner_tree,
                     _private_export=export_startup, _private_provenance=provenance)
    exec(compile(activation_tree(), str(ACTIVATION) + ':private_startup', 'exec'), namespace)
    namespace['activate']()


def site_tree(d):
    tree, original, changes = d.actor_startup_tree()
    matches = 0
    for parent in ast.walk(tree):
        for field, nodes in ast.iter_fields(parent):
            if isinstance(nodes, list):
                for i, n in enumerate(nodes):
                    if isinstance(n, ast.ImportFrom) and n.module == 'vllm30_v2_activation_v5' and [a.name for a in n.names] == ['activate']:
                        nodes[i] = ast.parse('activate = _private_activate').body[0]; matches += 1
    require(matches == 1, 'One real original activation namespace binding')
    return ast.fix_missing_locations(tree), original, changes


def start_site(path):
    _, d = manifest_gate(Path(path), runtime=True)
    tree, original, _ = site_tree(d)
    exec(compile(tree, str(original), 'exec'), dict(__file__=str(original),
         __name__='_private_actor_startup_site', diagnostic=d, _private_activate=private_activate))


def worker_tree():
    original = ast.parse(source(ACTOR))
    original = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == 'worker')
    tree = copy.deepcopy(original)
    edits = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.Tuple) and all(isinstance(x, ast.Constant) for x in n.elts) and ast.literal_eval(n) == ('imports', 'capture', 'resident', 'cache'):
            n.elts.append(ast.Constant('startup')); edits += 1
        if isinstance(n, ast.Call) and ast.unparse(n.func) == 'env.update':
            n.keywords.extend([ast.keyword(arg=ENV, value=ast.parse('str(Path(path).resolve())', mode='eval').body),
                ast.keyword(arg='GRPO31_RESIDENT_DECODE_STARTUP_ADMISSION',
                    value=ast.parse("m['private_actor_startup']['admission']['path']", mode='eval').body)])
            edits += 1
    require(edits == 2, 'Only export directory and two private environment bindings')
    inverse = copy.deepcopy(tree)
    for n in ast.walk(inverse):
        if isinstance(n, ast.Tuple) and n.elts and isinstance(n.elts[-1], ast.Constant) and n.elts[-1].value == 'startup': n.elts.pop()
        if isinstance(n, ast.Call) and ast.unparse(n.func) == 'env.update': n.keywords = [k for k in n.keywords if k.arg not in (ENV, 'GRPO31_RESIDENT_DECODE_STARTUP_ADMISSION')]
    require(ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False), 'Whole worker-body inverse')
    return ast.fix_missing_locations(ast.Module(body=[tree], type_ignores=[]))


def run_worker(path):
    path = Path(path)
    _, d = manifest_gate(path, runtime=True)
    private_site = path.parent / 'private-startup-site'
    require(not private_site.exists() and not private_site.is_symlink(), 'Create-only private site')
    private_site.mkdir(mode=0o700)
    raw = SITE.read_bytes()
    require(sha(raw) == json.loads(PREPARATION.read_bytes())['packet']['site-v1.py']['sha256'], 'Exact private site source')
    with (private_site / 'sitecustomize.py').open('xb') as stream: stream.write(raw)
    private_d = ModuleType('_private_worker_preflight')
    private_d.__dict__.update(d.__dict__)
    private_d.preflight = lambda value, runtime=False: manifest_gate(Path(value), runtime)[0]
    namespace = dict(Path=Path, os=os, __name__='_private_actor_worker', d=private_d, SITE=private_site)
    tmp_tree = ast.parse(source(ACTOR))
    tmp = next(n for n in tmp_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'private_tmp')
    exec(compile(ast.Module(body=[tmp], type_ignores=[]), str(ACTOR), 'exec'), namespace)
    exec(compile(worker_tree(), str(ACTOR) + ':private_startup', 'exec'), namespace)
    namespace['worker'](path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true')
    parser.add_argument('--admission')
    args = parser.parse_args()
    if not args.assemble:
        print(json.dumps(dict(status='DEFAULT_OFF_PRIVATE_STARTUP', actor_launches=0, framework_imports=0)))
        return
    require(args.admission and Path(args.admission).is_absolute(), 'Absolute separately root-admitted authority')
    path = Path(args.admission)
    print(json.dumps(build(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path.read_bytes()))), indent=2))


if __name__ == '__main__':
    main()
