"""CPU AST/mock namespaces only; no real actor, framework, native library, or weights."""
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import re
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-private-actor-megakernel-startup-resume-20261011-'
began = time.monotonic()
source_bytes = 0
gates = []
negatives = 0


def load(path):
    global source_bytes
    raw = path.read_bytes(); source_bytes += len(raw)
    ns = dict(__name__='_source_proof_module', __file__=str(path))
    exec(compile(raw, str(path), 'exec'), ns)
    return SimpleNamespace(**ns)


def reject(fn, exceptions=(ValueError, FileExistsError)):
    global negatives
    try: fn()
    except exceptions: negatives += 1; return
    raise AssertionError('Required rejection absent')


def main():
    global source_bytes
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    a = load(HERE / (PREFIX + 'assembly-v1.py'))
    # Own compact temporary outputs only. Never write an actor/service artifact.
    with tempfile.TemporaryDirectory(prefix=PREFIX) as text:
        tmp = Path(text)
        writes = []
        reads = [0]
        def audit(event, args):
            if event == 'import' and str(args[0]).split('.')[0] in ('torch', 'vllm', 'triton'):
                raise AssertionError('Framework import forbidden')
            if event == 'open':
                value, mode, flags = args
                if isinstance(value, int): return
                path = Path(value)
                assert not (path.suffix == '.so' and 'site-packages/vllm' in str(path)) and path.name != 'model.safetensors' and 'source_archive' not in str(path)
                write = any(x in str(mode or '') for x in 'wax+') or isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR))
                if write:
                    assert path.is_relative_to(tmp) or path == HERE / (PREFIX + 'proof-v1.json'), 'Reserved write: ' + str(path)
                    writes.append(str(path))
                elif path.is_file():
                    assert path.stat().st_size <= 1024**2
                    reads[0] += path.stat().st_size
                    assert reads[0] <= 32 * 1024**2
        sys.addaudithook(audit)
        for suffix in ('assembly-v1.py', 'worker-v1.py', 'site-v1.py'):
            raw = (HERE / (PREFIX + suffix)).read_bytes()
            ns = dict(__name__='_default_off', __file__=str(HERE / (PREFIX + suffix)))
            exec(compile(raw, ns['__file__'], 'exec'), ns)
            if 'main' in ns:
                old = sys.argv; sys.argv = [ns['__file__']]
                try:
                    with contextlib.redirect_stdout(io.StringIO()) as stream: ns['main']()
                    assert json.loads(stream.getvalue())['actor_launches'] == 0
                finally: sys.argv = old
        gates.append('All physical default-off entry namespaces perform no actor or framework action')
        tree = a.activation_tree(); compile(tree, str(a.ACTIVATION), 'exec')
        a.worker_tree(); d = a.diagnostic(dict(path=str(tmp / 'future-diagnostic.json')))
        site, _, changes = a.site_tree(d); compile(site, 'actual_private_site', 'exec')
        assert changes == dict.fromkeys(changes, 1)
        site_calls = [ast.unparse(n) for n in ast.walk(site) if isinstance(n, ast.Call)]
        assert 'install_resident(updated_policy=policy_version != \'base\')' in site_calls
        assert 'install_head()' in site_calls and 'install_finish()' in site_calls
        assert 'diagnostic.install_numeric(manifest_path)' in site_calls
        r = a.route(); actual = r.private_runner_tree(); compile(actual, str(r.RUNNER), 'exec')
        assert a.provenance(a.TARGET)['compiled_AST_sha256'] == hashlib.sha256(ast.dump(actual, include_attributes=False).encode()).hexdigest()
        assert a.provenance('vllm.v1.engine.output_processor') is None
        gates.append('Whole activation, worker and prior runner inverses; original PP1/head/scheduler/numeric installers retained')
        # Actual transformed loader methods; strict source guards execute. The
        # framework module body is a declared two-line metadata namespace mock.
        class Loader:
            def __init__(self, name, path): self.path = str(path)
            def exec_module(self, module): exec(self.get_code(module.__name__), module.__dict__)
        records = []
        observed = []
        mock_tree = lambda: ast.parse("observed = _resident_decode_startup_witness('actual_namespace_marker')")
        ns = dict(importlib=SimpleNamespace(machinery=SimpleNamespace(SourceFileLoader=Loader)), Path=Path,
            hashlib=hashlib, STAGED=r.RUNNER.parents[4], PINNED={a.TARGET:('vllm/v1/worker/gpu/model_runner.py', 'original', r.RUNNER_SHA)},
            _private_target=a.TARGET, _private_runner_tree=mock_tree,
            _private_export=lambda obj: observed.append(obj) or {'mock_metadata': True},
            _private_provenance=a.provenance, validate_pins=lambda root, stage: None,
            digest=lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
            _receipt=lambda directory, name, row: records.append(row), os=os, BOOT_ID='mock-boot', VERSION='0.30.0', time=time)
        loader_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == '_PinnedLoader')
        exec(compile(ast.Module(body=[loader_node], type_ignores=[]), 'actual_transformed_activation_loader', 'exec'), ns)
        module = ModuleType(a.TARGET); module.__file__ = str(r.RUNNER)
        loader = ns['_PinnedLoader'](a.TARGET, r.RUNNER, a.ROOT, tmp)
        loader._exec_pinned(module)
        assert observed == ['actual_namespace_marker'] and module.observed == {'mock_metadata': True}
        assert records[0]['staged_sha256'] == r.RUNNER_SHA and records[0]['private_compiled_source_transform']['companion_route_sha256'] == a.PINS[str(a.ROUTE)]
        wrong = ModuleType(a.TARGET); wrong.__file__ = str(tmp / 'other.py')
        reject(lambda: loader._exec_pinned(wrong), (RuntimeError,))
        bad = ns['_PinnedLoader'](a.TARGET, HERE / (PREFIX + 'site-v1.py'), a.ROOT, tmp)
        reject(lambda: bad.get_code(a.TARGET), (RuntimeError,))
        gates.append('Actual loader get_code/_exec_pinned bind hook before compiled module, retain source/file guards and explicit transform receipt')
        # Actual export code, explicit startup metadata mock. No claim that an
        # actual GPU object/native mapping was validated by this source proof.
        manifest = tmp / 'manifest.json'; manifest.write_text('{}')
        (tmp / 'startup').mkdir(mode=0o700)
        fake = dict(pid=99, boot_id='mockboot', serving_M1_calibration_eligible=False)
        original_route, original_gate = a.export_startup.__globals__['route'], a.export_startup.__globals__['manifest_gate']
        def mock_route(fn):
            result = ModuleType('_declared_startup_metadata_mock')
            result.__dict__.update(r.__dict__)
            result.startup_witness = fn
            return result
        a.export_startup.__globals__['route'] = lambda: mock_route(lambda obj: dict(fake))
        a.export_startup.__globals__['manifest_gate'] = lambda path, runtime: (dict(private_actor_startup={'admission': {'strict_mock': True}}, actor_argv=['unchanged-native-argv']), None)
        old_env = os.environ.get(a.ENV); os.environ[a.ENV] = str(manifest)
        try:
            result = a.export_startup('declared_metadata_object_mock')
            raw = Path(result['exported_path']).read_bytes()
            assert len(raw) == result['exported_bytes'] <= 65536 and hashlib.sha256(raw).hexdigest() == result['exported_sha256']
            reject(lambda: a.export_startup('declared_metadata_object_mock'))
            a.export_startup.__globals__['route'] = lambda: mock_route(lambda obj: None)
            assert a.export_startup(None) is None
            a.export_startup.__globals__['route'] = lambda: mock_route(lambda obj: dict(fake, excess='x'*65536))
            reject(lambda: a.export_startup('declared_metadata_object_mock'))
            (tmp / 'startup').chmod(0o755)
            a.export_startup.__globals__['route'] = lambda: mock_route(lambda obj: dict(fake))
            reject(lambda: a.export_startup('declared_metadata_object_mock'))
        finally:
            a.export_startup.__globals__['route'] = original_route
            a.export_startup.__globals__['manifest_gate'] = original_gate
            if old_env is None: os.environ.pop(a.ENV, None)
            else: os.environ[a.ENV] = old_env
        gates.append('Actual bounded exclusive nofollow metadata export, disabled return, duplicate/oversize/directory rejection; callbacks restored')
        # Admission body with strict, SHA-described RAM metadata records; full
        # actual original model/header preflight is deliberately NOT executed.
        limits = {'CPU_threads':8, 'RAM_GiB':64, 'outer_wall_seconds':300, 'TimeoutStopSec':90,
                  'disk_output_GiB':16, 'swap_allowed':False, 'GPU_indices':[0], 'exclude_GPU6':True}
        prep = {'schema':'grpo31_private_actor_startup_preparation_v1', 'source_proof_passed':True,
                'dispatch_ready':False, 'future_root_resource_envelope':limits}
        diagnostic = {'schema':'grpo31_current_serving_diagnostic_plan_v1', 'diagnostic_only':True, 'GPU_input_layout':'none'}
        plan = dict(schema='grpo31_resident_decode_startup_admission_v1',root_authorized_once=True,diagnostic_only=True,
                    policy_version='base',selected_layer=5,root_lifecycle_admitted=True,
                    private_preparation={'path':str(a.PREPARATION)}, original_diagnostic_packet={'path':'strict_ram_diagnostic'},root_runtime_limits=limits)
        old_record = a.admission.__globals__['record']
        def memory(spec, cap=1024**2):
            if spec['path'] == str(a.PREPARATION): return prep
            if spec['path'] == 'strict_ram_diagnostic': return diagnostic
            assert spec['path'] == 'strict_ram_plan'; return plan
        a.admission.__globals__['record'] = memory
        try:
            assert a.admission({'path':'strict_ram_plan'}) == (plan, prep)
            for key in ('root_authorized_once','diagnostic_only','root_lifecycle_admitted'):
                old=plan[key]; plan[key]=False; reject(lambda:a.admission({'path':'strict_ram_plan'})); plan[key]=old
            old=plan['root_runtime_limits'];plan['root_runtime_limits']={'CPU_threads':9};reject(lambda:a.admission({'path':'strict_ram_plan'}));plan['root_runtime_limits']=old
            old=prep['dispatch_ready'];prep['dispatch_ready']=True;reject(lambda:a.admission({'path':'strict_ram_plan'}));prep['dispatch_ready']=old
        finally:a.admission.__globals__['record']=old_record
        gates.append('Admission preserves held preparation, explicit root original authority and exact external resource envelope; missing root authority rejects')
        worker = a.worker_tree()
        calls = [ast.unparse(n.func) for n in ast.walk(worker) if isinstance(n, ast.Call)]
        assert calls.count('os.execvpe') == 1 and 'subprocess.run' not in calls
        assert 'os.chdir' in calls and 'd.preflight' in calls
        out = tmp / 'worker'; out.mkdir(mode=0o700)
        native_argv = d.recipe('actor', 'RESUMHEADPP1MOCK1', 8123)
        m = dict(id='RESUMHEADPP1MOCK1',unit='grpo-lab-resumheadpp1mock1.service',private_TMP=str(tmp/'private-worker-tmp'),model_witness={'declared_metadata_mock':True},
                 resource_request={'physical_gpu_indices':[0]},actor_argv=native_argv,native_policy_geometry={'declared_PP1_mock':True},
                 scope='startup metadata only',private_actor_startup={'admission':{'path':str(tmp/'startup-authority.json')}})
        executions=[]; metadata=[]; preflight=[]
        fake_env=dict(os.environ,INVOCATION_ID='a'*32)
        fake_os=SimpleNamespace(environ=fake_env,getuid=os.getuid,getpid=os.getpid,chdir=lambda value:executions.append(('chdir',value)),
            execvpe=lambda command,argv,env:executions.append(('exec',command,argv,env)))
        fake_d=SimpleNamespace(ROOT=a.ROOT,ADAPTERS=a.ADAPTERS,SCHEMA=d.SCHEMA,require=d.require,
            preflight=lambda path,runtime:preflight.append((path,runtime)) or m,
            write=lambda path,value:metadata.append((path,value)))
        namespace=dict(Path=Path,os=fake_os,d=fake_d,SITE=out/'private-startup-site',__file__=str(a.ACTOR),
                       private_tmp=lambda identity:tmp/'private-worker-tmp')
        exec(compile(worker,'actual_original_worker_with_private_env','exec'),namespace)
        namespace['worker'](out/'manifest.json')
        assert preflight==[(out/'manifest.json',True)] and len(metadata)==3
        assert {p.name for p in out.iterdir()}=={'imports','capture','resident','cache','startup'}
        assert executions[1][1:3]==(native_argv[0],native_argv)
        env=executions[1][3]
        assert env[a.ENV]==str(out/'manifest.json') and env['GRPO31_RESIDENT_DECODE_STARTUP_ADMISSION']==m['private_actor_startup']['admission']['path']
        assert env['PYTHONPATH'].split(':')==[str(out/'private-startup-site'),str(HERE),str(a.ADAPTERS)]
        assert env['CUDA_VISIBLE_DEVICES']=='0' and env['VLLM_USE_V2_MODEL_RUNNER']=='1'
        reject(lambda:namespace['worker'](out/'manifest.json'))
        gates.append('Actual original worker body executes unchanged native argv with exact private SITE/authority environment and fresh private directories; repeated setup rejects')
        # Original cleanup functions, with only service/PID observations mocked.
        cleanup_path=a.LAB/'orchestration/qatservicev90_eval_parent_support_v1.py'
        cleanup_raw=cleanup_path.read_bytes()
        nodes=[n for n in ast.parse(cleanup_raw).body if isinstance(n,ast.FunctionDef) and n.name in ('identity','stop_owned','terminal_owned')]
        cns=dict(Ops=object,Path=Path,time=time,INVOCATION=re.compile('[a-f0-9]{32}'))
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(cleanup_path),'exec'),cns)
        unit='grpo-lab-resumheadpp1mock1.service'
        row={'MainPID':'101','InvocationID':'b'*32,'ControlGroup':'/user.slice/'+unit,'ActiveState':'active'}
        stopped=[]
        class Ops:
            def show(self,unit):return dict(row)
            def cmdline(self,pid):return native_argv
            def start_ticks(self,pid):return 123 if row['MainPID']=='101' else None
            def cgroup_pids(self,group):return [101] if row['MainPID']=='101' else []
            def terminate_exact_pid(self,pid,ticks):
                stopped.append((pid,ticks));row.update(MainPID='0',ActiveState='inactive',ControlGroup='')
        ops=Ops();owner=cns['identity'](ops,unit,[native_argv],invocation='b'*32);owner['allowed_cmdlines']=[native_argv]
        for field,new in [('main_pid',102),('main_start_ticks',124),('control_group','other')]:
            wrong=dict(owner);wrong[field]=new;reject(lambda:cns['stop_owned'](ops,wrong),(RuntimeError,));assert stopped==[]
        assert cns['stop_owned'](ops,owner)=='signaled_exact_pid_terminal' and stopped==[(101,123)]
        gates.append('Original identity/stop_owned/terminal_owned bodies preserve exact PID/start/invocation/cgroup cleanup; foreign owners never signaled')
        record_out = dict(schema='grpo31_private_actor_startup_CPU_source_proof_v1', passed=True, gates=gates,
            negative_controls=negatives, mock_scope='Actual AST/loader/export/admission bodies with declared metadata/framework-body mocks; no actual model preflight, resident objects, library maps, service, or UUID join.',
            actual_startup_or_calibration_eligible=False, resource=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),math_threads=1,
            CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], wall_seconds=time.monotonic()-began,
            peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, logical_source_and_metadata_read_bytes=reads[0]+source_bytes,
            framework_imports=0,GPU_calls=0,actor_launches=0,actual_model_tensor_native_library_trace_archive_payload_bytes=0),
            remaining_holds=['Independent source review','Root current diagnostic/model/header/native-library authority','Original parent lease/port/service/resource admission and exact cleanup','Actual process/GPU UUID join','Actual represented serving M1 input/output and calibration'])
        assert record_out['resource']['logical_source_and_metadata_read_bytes'] < 32 * 1024**2
        output = HERE / (PREFIX + 'proof-v1.json')
        output.write_text(json.dumps(record_out,indent=2)+'\n')
    print(json.dumps({'passed':True,'gates':len(gates),'negative_controls':negatives,'resource':record_out['resource']}))


if __name__ == '__main__':main()
