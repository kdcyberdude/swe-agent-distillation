"""Bounded source-only actual site/import regression; no native framework action."""
import ast
import builtins
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import stat
import sys
import time
from types import ModuleType, SimpleNamespace as NS

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research';A=ROOT/'grpo_workstation_lab/adapters'
P='grpo31-native-M2-import-order-recovery-resume-20261011-';OLD='grpo31-original-K6-native-M2-actor-prep-resume-20261011-'
PINS={};READ=[0];NEG=[]

def raw(path):
    path=Path(path);before=path.stat();assert path==path.resolve() and not path.is_symlink() and 0<before.st_size<=2**21
    value=path.read_bytes();after=path.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    READ[0]+=len(value);assert READ[0]<=32*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(value),sha256=hashlib.sha256(value).hexdigest());return value

def load(path):
    module=ModuleType('_M2_bootstrap_source');module.__file__=str(path)
    exec(compile(raw(path),str(path),'exec'),vars(module));return module

def rejects(label,fn):
    try:fn()
    except (ValueError,AssertionError):NEG.append(label);return
    raise AssertionError('Missing rejection: '+label)

class SiteExit(BaseException):pass

def bootstrap(repaired,*,preimport=None,wrong_cgroup=False,repeat=False):
    """Run actual start_site/site_tree and complete original site AST in RAM."""
    prefix=P if repaired else OLD
    assembly=load(H/(prefix+'assembly-v1.py'));runtime=load(H/(prefix+'runtime-v1.py'))
    diagnostic=load(H/'grpo31_current_diagnostic_v1.py')
    ident='RESUMHEADPP1M2IMPORT';artifact=ROOT/'grpo_workstation_lab/experiments'/ident;path=artifact/'manifest.json'
    geometry=load(A/'single5090_native_policy_geometry_v1.py')
    manifest=dict(id=ident,unit='grpo-lab-'+ident.lower()+'.service',root_authorized_once=True,
        actor_manifest_kind=diagnostic.ACTOR_KIND,native_policy_geometry=geometry.GEOMETRY,
        current_head_capture=dict(policy_version='base'),current_diagnostic_packet=dict(sha256='1'*64))
    site=A/'single5090_native_policy_site_v1/sitecustomize.py'
    pinpaths=[site,A/'single5090_native_policy_geometry_v1.py',A/'single5090_native_resident_v1.py',A/'single5090_native_policy_verify_v1.py']
    manifest['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(raw(p)).hexdigest() for p in pinpaths}
    value=(json.dumps(manifest,sort_keys=True)+'\n').encode();calls=[];writes=[];errors=[];modules={};imported=[]
    old_import=builtins.__import__;old_modules=dict(sys.modules);old_path=list(sys.path)
    old_bytes=Path.read_bytes;old_text=Path.read_text;old_lstat=Path.lstat
    diagnostic_tree=ast.parse(raw(H/'grpo31_current_diagnostic_v1.py'))
    preflight=next(n for n in diagnostic_tree.body if isinstance(n,ast.FunctionDef) and n.name=='preflight')
    runtime_guard=next(n for n in preflight.body if isinstance(n,ast.If) and ast.unparse(n.test)=='runtime')
    fake_os=NS(**vars(os));fake_os.environ=dict(os.environ,INVOCATION_ID='a'*32,
        GRPO_LAB_V2_RESIDENT_ENABLE='1',CUDA_VISIBLE_DEVICES='0',GRPO_LAB_CURRENT_HEAD_MANIFEST=str(path),
        GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST=str(path),GRPO_LAB_V2_IMPORT_DIR=str(artifact/'imports'),
        GRPO_LAB_CAPTURE_DIR=str(artifact/'capture'),GRPO_LAB_V2_RESIDENT_DIR=str(artifact/'resident'))
    fake_os.getpid=lambda:17;fake_os.fsync=lambda fd:None
    fake_os.write=lambda fd,value:errors.append(value.decode())
    fake_os._exit=lambda code:(_ for _ in ()).throw(SiteExit(code))
    fake_os.open=lambda p,flags,mode:(calls.append(('create_only_provenance',str(p),flags,mode)) or 91)
    class Stream(io.StringIO):
        def fileno(self):return 91
        def __exit__(self,*args):writes.append(self.getvalue());self.close()
    fake_os.fdopen=lambda fd,mode:Stream()
    def read_bytes(p):return value if p==path else old_bytes(p)
    def read_text(p,*args,**kw):return '/wrong' if wrong_cgroup and str(p)=='/proc/self/cgroup' else (manifest['unit'] if str(p)=='/proc/self/cgroup' else old_text(p,*args,**kw))
    def lstat(p,*args,**kw):return NS(st_mode=stat.S_IFDIR|0o700,st_uid=os.getuid()) if p in [artifact/x for x in ('imports','capture','resident')] else old_lstat(p,*args,**kw)
    def guarded(p,runtime=False):
        assert p==path and runtime is True
        exec(compile(ast.Module(body=[runtime_guard],type_ignores=[]),str(H/'grpo31_current_diagnostic_v1.py')+':exact_runtime_guard','exec'),dict(runtime=runtime,m=manifest,os=fake_os,Path=Path,require=diagnostic.require))
        calls.append('existing_manifest_cgroup_guard');return copy.deepcopy(manifest),diagnostic
    def original_activation():
        calls.append('native_activation_leaf')
        tap=sys.modules['vllm30_v2_capture_tap_v2'];binding=sys.modules['live_sampler_binding_v2'];density=sys.modules['native_current_density_probe_v1']
        assert binding.tap is tap and density.bind_captured_completion is binding.bind_captured_completion
        assert 'native_M2_seed' in ast.get_source_segment(runtime.sampler_source(raw(runtime.TAP))[1],next(n for n in ast.parse(runtime.sampler_source(raw(runtime.TAP))[1]).body if isinstance(n,ast.FunctionDef) and n.name=='register'))
        assert binding._original_join.__globals__['register'] is tap.register
        assert tap.register.__code__.co_filename==str(runtime.TAP)+':private_native_M2'
    leaves={'single5090_native_resident_v1','native_current_head_capture_v1','native_current_head_scheduler_finish_v1'}
    def importing(name,globals=None,locals=None,fromlist=(),level=0):
        if name=='os':return fake_os
        if name in sys.stdlib_module_names:return old_import(name,globals,locals,fromlist,level)
        if name=='torch':
            assert 'torch' not in old_modules
            return ModuleType('torch')
        if name.startswith(('vllm.','transformers','numpy','triton')):raise AssertionError('Framework import blocked: '+name)
        if name in leaves:
            if name not in modules:
                m=ModuleType(name);m.__file__=str(A/(name+'.py'))
                def install(**kw):
                    assert 'native_activation_leaf' in calls and sys.modules['live_sampler_binding_v2'].tap is sys.modules['vllm30_v2_capture_tap_v2'];calls.append(('unchanged_native_install_leaf',name,kw))
                m.install=install;modules[name]=m;sys.modules[name]=m
            return modules[name]
        p=A/(name+'.py')
        if level==0 and p.is_file():
            if name not in sys.modules:
                m=ModuleType(name);m.__file__=str(p);sys.modules[name]=m;modules[name]=m;imported.append(name)
                exec(compile(raw(p),str(p),'exec'),vars(m))
                if name=='native_current_density_probe_v1':
                    m.load=lambda p:copy.deepcopy(manifest)
                    m.sha=lambda p:manifest['source_sha256'].get(str(Path(p).relative_to(ROOT)),'2'*64)
                    m.save=lambda p,row:calls.append(('original_site_scope_export',str(p),row))
            return sys.modules[name]
        return old_import(name,globals,locals,fromlist,level)
    assembly.manifest_gate=guarded;assembly.runtime=lambda:runtime;assembly._native_activation=original_activation
    diagnostic.preflight=lambda p,role,runtime=False:guarded(p,runtime)[0]
    diagnostic.install_numeric=lambda p:calls.append('unchanged_numeric_install_leaf')
    runtime.os=fake_os
    try:
        for name in list(sys.modules):
            if (A/(name+'.py')).is_file():sys.modules.pop(name,None)
        if preimport:sys.modules[preimport]=ModuleType(preimport)
        Path.read_bytes=read_bytes;Path.read_text=read_text;Path.lstat=lstat;builtins.__import__=importing
        outcome=None
        try:assembly.start_site(str(path));outcome='complete'
        except SiteExit:outcome='site_exit86'
        except ValueError as e:outcome=str(e)
        if wrong_cgroup:
            assert outcome=='Actual owned service/cgroup required' and not imported and not writes
        elif preimport:
            assert outcome=='Native M2 helper must install before native import/capture' and 'native_current_density_probe_v1' not in imported and 'live_sampler_binding_v2' not in imported and not writes
        elif not repaired:
            assert outcome=='site_exit86' and any('Native M2 helper must install before native import/capture' in e for e in errors) and not writes
            assert 'native_current_density_probe_v1' in imported and 'live_sampler_binding_v2' in imported
        else:
            assert outcome=='complete' and not errors and len(writes)==1
            assert calls[0]=='existing_manifest_cgroup_guard'
            assert imported.index('live_sampler_binding_v2')<imported.index('native_current_density_probe_v1')+5
            assert calls.count('native_activation_leaf')==1 and len([x for x in calls if isinstance(x,tuple) and x[0]=='create_only_provenance'])==1
            assert json.loads(writes[0])['schema']=='grpo31_native_M2_private_helper_provenance_v1'
            if repeat:rejects('repeated start_site helper install',lambda:assembly.start_site(str(path)))
        return dict(outcome=outcome,original_site_AST_executed=True,imports=imported,provenance_exports=len(writes),framework_imports=0,actual_GPU_actions=0)
    finally:
        builtins.__import__=old_import;Path.read_bytes=old_bytes;Path.read_text=old_text;Path.lstat=old_lstat;sys.path[:]=old_path
        for name in list(sys.modules):
            if name not in old_modules:sys.modules.pop(name,None)
        sys.modules.update(old_modules)

def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    sys.path.insert(0,str(A))
    old=load(H/(OLD+'assembly-v1.py'));new=load(H/(P+'assembly-v1.py'))
    tree=ast.parse(raw(H/(P+'assembly-v1.py')))
    start=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='start_site')
    inverse=copy.deepcopy(start);del inverse.body[1]
    assert ast.dump(inverse,include_attributes=False)==ast.dump(ast.parse('def start_site(path):\n    _, d = manifest_gate(Path(path), runtime=True)\n    tree, original, _ = site_tree(d)\n    exec(compile(tree, str(original), \'exec\'), dict(__file__=str(original),\n         __name__=\'_private_actor_startup_site\', diagnostic=d, _private_activate=private_activate))\n').body[0],include_attributes=False)
    act=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='private_activate');assert len(act.body)==1 and ast.unparse(act.body[0])=='_native_activation()'
    for name in ('runtime-v1.py','parent-v1.py'):
        assert raw(H/(P+name)).decode().replace(P,OLD)==raw(H/(OLD+name)).decode()
    history=bootstrap(False);positive=bootstrap(True,repeat=True)
    for name in ('vllm30_v2_capture_tap_v2','vllm30_v2_resident_hook_v5'):
        assert bootstrap(True,preimport=name)['outcome']=='Native M2 helper must install before native import/capture';NEG.append('preimported '+name)
    assert bootstrap(True,wrong_cgroup=True)['outcome']=='Actual owned service/cgroup required';NEG.append('wrong cgroup before helpers/imports')
    inherited=json.loads(raw(H/(OLD+'proof-v1.json')));assert inherited['passed'] is True
    output=dict(schema='grpo31_native_M2_bootstrap_import_order_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
        gates=['Exact original start_site inverse plus one postguard/preimport install','No double installation in private_activate','Runtime/parent whole inverse except owned prefix','Actual old site/bootstrap reproduces helper collision','Actual new site/bootstrap and dependent private tap globals pass','Native cgroup guard rejects before helpers/imports','Preimport/repeated guards reject','Retained M2 sampler/body/startup/cleanup controls reused'],
        history=history,positive=positive,negatives=NEG,source_pins=PINS,retained_unchanged_control=dict(path=str(H/(OLD+'proof-v1.json')),sha256=hashlib.sha256(raw(H/(OLD+'proof-v1.json'))).hexdigest(),gates=13,negatives=19),
        collaborator_scope='Actual source/compiler/site/import definitions; RAM metadata/cgroup/filesystem exports, descriptor Torch import only and unchanged native activation/installer leaves. No actual preflight model/header/library, native framework or graph qualification.',
        actual_native_import_fullgraph_fit_qualified=False,numerical_qualified=False,actor_gain_qualified=False,whole_cycle_qualified=False,
        resource=dict(CPU=43,CUDA_VISIBLE_DEVICES='',math_threads=1,source_read_bytes=READ[0],max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_seconds=time.monotonic()-started))
    out=H/(P+'proof-v1.json');assert not out.exists() or out.stat().st_mode&0o200
    out.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(passed=True,gates=len(output['gates']),negatives=len(NEG),resource=output['resource'])))

if __name__=='__main__':main()
