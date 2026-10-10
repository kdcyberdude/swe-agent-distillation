"""One bounded physical-entry regression; all runtime filesystem/process operations use RAM."""
import ast
import builtins
import copy
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import resource
import signal
import sys
import time
from types import ModuleType, SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = 'grpo31-private-startup-entry-recovery-resume-20261011-'
OLD = 'grpo31-private-actor-megakernel-startup-resume-20261011-'
OUT = H / (P + 'proof-v1.json')
READ_BYTES = 0
SOURCE_PINS = {}
NEGATIVES = 0


def raw(path):
    global READ_BYTES
    path = Path(path)
    assert path.is_relative_to(ROOT) and path.suffix in ('.py', '.json')
    info = path.stat(); assert 0 < info.st_size <= 2**21
    value = path.read_bytes(); after = path.stat()
    assert len(value) == info.st_size and (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    READ_BYTES += len(value); assert READ_BYTES <= 32 * 2**20
    SOURCE_PINS[str(path.relative_to(ROOT))] = hashlib.sha256(value).hexdigest()
    return value


def module(path):
    m = ModuleType('_entry_proof_' + path.stem); m.__file__ = str(path)
    exec(compile(raw(path), str(path), 'exec'), vars(m))
    return m


def reject(call, expected=ValueError):
    global NEGATIVES
    try:
        call()
    except expected:
        NEGATIVES += 1
        return
    raise AssertionError('Negative control accepted')


class NativeExecReached(BaseException):
    pass


def physical(worker, old=False, mismatch=False, manifest_change=None):
    """The physical main/load/hash/assembly/run_worker/worker chain is executed."""
    prefix = OLD if old else P
    prep_path = H / (prefix + 'preparation-v1.json')
    prep_bytes = raw(prep_path)
    prep = json.loads(prep_bytes)
    prep_ref = dict(path=str(prep_path), bytes=len(prep_bytes), sha256=hashlib.sha256(prep_bytes).hexdigest())
    admission = dict(schema='grpo31_resident_decode_startup_admission_v1',
        root_authorized_once=True, diagnostic_only=True, policy_version='base', selected_layer=5,
        root_lifecycle_admitted=True, private_preparation=prep_ref,
        root_runtime_limits=prep['future_root_resource_envelope'],
        original_diagnostic_packet=dict(path=str(H / 'grpo31-current-boot-startup-authority-resume-20261011-diagnostic-plan-v1.json'),
                                        bytes=1, sha256='0' * 64))
    manifest_path = PurePosixPath(str(ROOT / 'grpo_workstation_lab/experiments/RESUMHEADPP1ENTRYPROOF/manifest.json'))
    admission['actor_manifest_path'] = str(manifest_path)
    manifest = dict(diagnostic_role='actor', policy_version='base', id='RESUMHEADPP1ENTRYPROOF',
        unit='grpo-lab-resumheadpp1entryproof.service', model_witness={'proof_descriptor': True},
        resource_request={'physical_gpu_indices': [0]},
        actor_argv=['/root-retained/native/actor', '--tensor-parallel-size', '1', '--pipeline-parallel-size', '1'],
        native_policy_geometry={'proof_descriptor': 'same native geometry'}, scope='proof descriptor',
        current_diagnostic_packet={k: admission['original_diagnostic_packet'][k] for k in ('path', 'sha256')},
        source_sha256=copy.deepcopy(prep['source_sha256']))
    manifest['source_sha256'][str(Path(admission['private_preparation']['path']).relative_to(ROOT))] = admission['private_preparation']['sha256']
    manifest['private_TMP'] = '/tmp/grpo31diag-' + hashlib.sha256(manifest['id'].encode()).hexdigest()[:16] + '-u1000'
    admission_ref = dict(path=str(H / (P + 'RAM-admission.json')), bytes=1, sha256='1' * 64)
    manifest['private_actor_startup'] = dict(schema='grpo31_private_actor_startup_manifest_extension_v1',
        admission=admission_ref, preparation=admission['private_preparation'], site_source=prep['packet']['site-v1.py'],
        generated_site_path=str(manifest_path.parent / 'private-startup-site/sitecustomize.py'),
        startup_export_directory=str(manifest_path.parent / 'startup'))
    manifest['command'] = ['/usr/bin/env', '--chdir=' + str(ROOT), str(ROOT / 'benchmarks/.venv/bin/python'),
                           str(worker), '--worker', '--manifest', str(manifest_path)]
    if manifest_change:
        manifest_change(manifest)
    memory, directories, writes, calls = {}, set(), [], []
    memory[str(manifest_path)] = json.dumps(manifest).encode()
    class RAMPath(PurePosixPath):
        def resolve(self): return self
        def exists(self): return str(self) in memory or str(self) in directories
        def is_symlink(self): return False
        def is_file(self): return str(self) in memory
        def stat(self):
            return SimpleNamespace(st_size=len(memory[str(self)]), st_dev=7, st_ino=13) if str(self) in memory else SimpleNamespace(st_dev=7, st_ino=13)
        def mkdir(self, mode):
            assert mode == 0o700 and not self.exists(); directories.add(str(self)); calls.append(('mkdir', str(self)))
        def read_bytes(self):
            if str(self) in memory: return memory[str(self)]
            return raw(Path(str(self)))
        def open(self, mode):
            assert mode == 'xb' and str(self) not in memory
            target = str(self)
            class Writer(io.BytesIO):
                def __exit__(self, *args): memory[target] = self.getvalue(); self.close()
            return Writer()
    def record(spec, cap=2**20):
        if spec == admission_ref: return copy.deepcopy(admission)
        if spec == admission['private_preparation']: return copy.deepcopy(prep)
        if spec == admission['original_diagnostic_packet']:
            return dict(schema='grpo31_current_serving_diagnostic_plan_v1', diagnostic_only=True, GPU_input_layout='none')
        raise AssertionError('Only declared RAM metadata records')
    def write(path, value):
        assert str(path).startswith(str(manifest_path.parent) + '/')
        writes.append((str(path), copy.deepcopy(value)))
    def exec_sentinel(binary, argv, env):
        frame = sys._getframe(1)
        assert frame.f_globals['__file__'] == str(H / 'grpo31_current_diagnostic_actor_v1.py')
        assert frame.f_code.co_filename == frame.f_globals['__file__'] + ':private_startup'
        assert binary == manifest['actor_argv'][0] and argv == manifest['actor_argv']
        assert len(writes) == 3 and {Path(p).name for p, _ in writes} == {
            'private_TMP_identity.json', 'current_model_stat_header_witness.json', 'server_config.json'}
        assert env['PYTHONPATH'].split(':') == [str(manifest_path.parent / 'private-startup-site'), str(H), str(ROOT / 'grpo_workstation_lab/adapters')]
        assert env['CUDA_VISIBLE_DEVICES'] == '0' and env['GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST'] == str(manifest_path)
        assert env['GRPO31_RESIDENT_DECODE_STARTUP_ADMISSION'] == admission_ref['path']
        assert all(k not in env for k in ('HF_TOKEN', 'OPENAI_API_KEY', 'GRPO31_OLD', 'VLLM_OLD', 'PYTHONHOME'))
        assert ('chdir', str(ROOT)) in calls
        calls.append(('native_exec_sentinel',)); raise NativeExecReached()
    real_exec = builtins.exec
    def private_exec(code, namespace=None, local=None):
        result = real_exec(code, namespace, local) if namespace is not None else real_exec(code)
        if namespace is not None and namespace.get('__file__') == str(H / (prefix + 'assembly-v1.py')) and 'run_worker' in namespace and not namespace.get('_proof_bound'):
            namespace['_proof_bound'] = True
            namespace['Path'] = RAMPath; namespace['record'] = record
            namespace['os'] = SimpleNamespace(environ={'INVOCATION_ID': 'f' * 32, 'HF_TOKEN': 'removed',
                'OPENAI_API_KEY': 'removed', 'GRPO31_OLD': 'removed', 'VLLM_OLD': 'removed', 'PYTHONHOME': 'removed'},
                getuid=lambda: 1000, getpid=lambda: 71, chdir=lambda p: calls.append(('chdir', str(p))), execvpe=exec_sentinel)
            diagnostic = ModuleType('_RAM_source_model_header_preflight')
            diagnostic.preflight = lambda path, role, runtime=False: copy.deepcopy(manifest)
            diagnostic.hashlib = hashlib; diagnostic.require = namespace['require']; diagnostic.write = write
            diagnostic.ROOT = ROOT; diagnostic.ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'; diagnostic.SCHEMA = 'original-diagnostic-descriptor'
            namespace['diagnostic'] = lambda packet: diagnostic
            if mismatch:
                original_tree = namespace['worker_tree']
                def wrong_tree():
                    tree = original_tree()
                    tree.body.append(ast.parse("__file__ = '/wrong/actor.py'").body[0])
                    return ast.fix_missing_locations(tree)
                namespace['worker_tree'] = wrong_tree
        return result
    saved_exec, saved_argv = builtins.exec, sys.argv
    builtins.exec = private_exec
    sys.argv = [str(worker), '--worker', '--manifest', str(manifest_path)]
    try:
        namespace = dict(__name__='__main__', __file__=str(worker))
        real_exec(compile(raw(worker), str(worker), 'exec'), namespace)
    finally:
        builtins.exec, sys.argv = saved_exec, saved_argv
    raise AssertionError('Physical worker returned before exec sentinel')


def main():
    assert os.sched_getaffinity(0) == {43} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); signal.alarm(120)
    begun = time.monotonic()
    gates = []
    audited_bytes = [0]
    allowed = {H / (prefix + suffix) for prefix in (P, OLD) for suffix in (
        'assembly-v1.py', 'worker-v1.py', 'site-v1.py', 'preparation-v1.json')}
    allowed.update({H / (P + 'parent-v1.py'), H / (P + 'proof-v1.py'), OUT,
        H / 'grpo31-private-startup-parent-resume-20261011-parent-v1.py',
        H / 'grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py',
        H / 'grpo31_current_diagnostic_actor_v1.py', ROOT / 'grpo_workstation_lab/adapters/vllm30_v2_activation_v5.py'})
    def imports(event, args):
        if event == 'import': assert args[0].split('.')[0] not in ('torch', 'vllm', 'triton', 'transformers')
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(ROOT):
                assert path in allowed, 'Declared source/metadata only'
                mode, flags = args[1], args[2]
                writes = mode is not None and any(c in mode for c in 'wa+') or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                if writes:
                    assert path == OUT, 'Only owned proof output'
                else:
                    size = path.stat().st_size; assert size <= 2**21
                    audited_bytes[0] += size; assert audited_bytes[0] <= 32 * 2**20
    sys.addaudithook(imports)
    prior = module(H / (OLD + 'assembly-v1.py')); repaired = module(H / (P + 'assembly-v1.py'))
    assert repaired._inverse == repaired._original
    assert ast.dump(prior.worker_tree(), include_attributes=False) == ast.dump(repaired.worker_tree(), include_attributes=False)
    assert ast.dump(prior.activation_tree(), include_attributes=False) == ast.dump(repaired.activation_tree(), include_attributes=False)
    gates.append('Exact whole assembly inverse; actor worker/native/math/request and compiled activation transforms unchanged')
    for suffix in ('worker-v1.py', 'site-v1.py'):
        current = raw(H / (P + suffix)).decode()
        inverse = current.replace(P + 'assembly-v1.py', OLD + 'assembly-v1.py').replace(
            hashlib.sha256(raw(H / (P + 'assembly-v1.py'))).hexdigest(), prior._prior_sha if hasattr(prior, '_prior_sha') else '3d84f18e09a4f18caa42690e17a20e82e9383fe65782ebed9c2343a3ae85f513')
        assert inverse.encode() == raw(H / (OLD + suffix))
    parent = module(H / (P + 'parent-v1.py'))
    assert parent._inverse == parent._original
    authority = parent.authority()
    assert authority.ASSEMBLY == H / (P + 'assembly-v1.py')
    assert authority.ASSEMBLY_SHA == hashlib.sha256(raw(authority.ASSEMBLY)).hexdigest()
    gates.append('Worker/site exact path-and-pin inverses; parent lease/owner/cleanup body exact, private authority assembly rebind only')
    for old in (True, False):
        worker = H / ((OLD if old else P) + 'worker-v1.py')
        if old:
            reject(lambda: physical(worker, old=True), NameError)
        else:
            try: physical(worker)
            except NativeExecReached: pass
            else: raise AssertionError('No positive exec sentinel')
    gates.append('Actual physical V1 reproduces missing __file__; successor physical loader/run_worker reaches native exec only after original TMP/metadata/environment joins')
    worker = H / (P + 'worker-v1.py')
    reject(lambda: physical(worker, mismatch=True))
    for change in (
        lambda m: m['command'].__setitem__(3, str(H / (OLD + 'worker-v1.py'))),
        lambda m: m.__setitem__('policy_version', 'other'),
        lambda m: m.__setitem__('diagnostic_role', 'compactor'),
        lambda m: m['private_actor_startup'].__setitem__('generated_site_path', '/wrong/site.py'),
        lambda m: m['private_actor_startup'].__setitem__('site_source', {'sha256': '0' * 64}),
        lambda m: m['source_sha256'].__setitem__('benchmarks/training_perf/research/' + P + 'assembly-v1.py', '0' * 64),
    ):
        reject(lambda: physical(worker, manifest_change=change))
    gates.append('Identity mismatch and six altered command/policy/role/site/full-source joins reject before native exec')
    for suffix in ('assembly-v1.py', 'worker-v1.py', 'parent-v1.py'):
        path = H / (P + suffix); saved = sys.argv; sys.argv = [str(path)]
        try:
            namespace = dict(__name__='__main__', __file__=str(path))
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()) as out: exec(compile(raw(path), str(path), 'exec'), namespace)
            result = json.loads(out.getvalue()); assert result.get('actor_launches', result.get('GPU_service_queue_actions')) == 0
        finally: sys.argv = saved
    gates.append('All three physical default-off entrypoints perform zero actor/service/framework/GPU actions')
    result = dict(schema='grpo31_private_startup_entry_recovery_CPU_source_proof_v1', passed=True,
        gates=gates, negative_controls=NEGATIVES, source_sha256=SOURCE_PINS,
        scope='Physical main/hash/load/compiled worker, strict RAM manifest/TMP/env and native exec sentinel; original model/header preflight is a disclosed metadata collaborator',
        retained_control='V1 physical NameError __file__ after metadata/TMP/directory setup; no V1 files changed',
        runtime_authority_issued=False, dispatch_ready=False, actual_startup_or_calibration_eligible=False,
        resource=dict(CPU_affinity=[43], math_threads=1, CUDA_VISIBLE_DEVICES='', wall_seconds=time.monotonic()-begun,
                      peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, source_metadata_read_bytes=audited_bytes[0], logical_raw_helper_read_bytes=READ_BYTES,
                      framework_imports=0, GPU_service_queue_calls=0, model_header_library_tensor_trace_archive_payload_bytes=0),
        remaining_holds=['Independent source review', 'Fresh exact root manifest/startup admission/parent permit/source map',
            'Root current model/header/native-library/lease/resource checks', 'Actual startup UUID/owner export and cleanup',
            'HTTP ready/M1 numerical/whole-cycle learner/performance/training quality'])
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, gates=len(gates), negatives=NEGATIVES, resource=result['resource'])))


if __name__ == '__main__': main()
