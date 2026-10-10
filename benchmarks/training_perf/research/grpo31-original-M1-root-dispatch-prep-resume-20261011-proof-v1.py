"""Focused new builder/wrapper CPU proof; no authority, model preflight or dispatch."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import resource
import signal
import sys
import time
from types import ModuleType,SimpleNamespace

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-root-dispatch-prep-resume-20261011-'
R='grpo31-original-M1-runtime-next-resume-20261011-'
OUT=H/(P+'proof-v1.json');PINS={};READ=0;NEG=0
def read(path):
    global READ
    path=Path(path);before=path.stat();assert 0<before.st_size<=2**21
    raw=path.read_bytes();assert len(raw)==before.st_size
    READ+=len(raw);assert READ<=32*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());return raw
def load(path):
    m=ModuleType('_M1_dispatch_CPU_proof');m.__file__=str(path)
    exec(compile(read(path),str(path),'exec'),vars(m));return m
def ref(path,raw):return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def encode(row):return (json.dumps(row,sort_keys=True,indent=2)+'\n').encode()
def reject(call):
    global NEG
    try:call()
    except (ValueError,KeyError):NEG+=1;return
    raise AssertionError('Negative accepted')

def builder_entry(helper,runtime_proof):
    runtime=load(H/(R+'runtime-v1.py'));builder=helper.current()
    assembly=builder.load(helper.ASSEMBLY,helper.ASSEMBLY_SHA)
    prior=builder.load(builder.PRIOR,builder.PRIOR_SHA)
    _,diagnostic_ref=prior.metadata(builder.DIAGNOSTIC,builder.DIAGNOSTIC_SHA)
    current_raw,current_ref=prior.metadata(builder.PREPARATION)
    private_path=H/(R+'preparation-v1.json');private_raw=read(private_path);private=json.loads(private_raw);private_ref=ref(private_path,private_raw)
    manifest_id='RESUMHEADPP1M1DISPATCHPROOF';port=18261;output=ROOT/'grpo_workstation_lab/experiments'/manifest_id/'manifest.json'
    original=json.loads(read(ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1MEGASTART11B/manifest.json'))
    manifest=copy.deepcopy(original);manifest['id']=manifest_id;manifest['resource_request']['ports']=[port];manifest['resource_request']['artifact_root']=str(output.parent)
    manifest['command']=assembly.worker_command(output)
    manifest['source_sha256'].update(private['source_sha256']);manifest['source_sha256'][str(private_path.relative_to(ROOT))]=private_ref['sha256']
    startup=dict(schema='grpo31_resident_decode_startup_admission_v1',root_authorized_once=True,diagnostic_only=True,policy_version='base',selected_layer=5,
        root_lifecycle_admitted=True,private_preparation=private_ref,root_runtime_limits=private['future_root_resource_envelope'],
        original_diagnostic_packet=diagnostic_ref,root_current_boot_authority_preparation=current_ref,actor_manifest_path=str(output),port=port)
    startup_path=H/(P+'RAM-startup-authority.json');startup_raw=encode(startup);startup_ref=ref(startup_path,startup_raw)
    manifest['private_actor_startup'].update(admission=startup_ref,preparation=private_ref,site_source=private['packet']['site-v1.py'])
    row=runtime_proof.runtime_row(runtime,manifest,startup_ref);runtime_path=H/(P+'RAM-runtime-authority.json');runtime_raw=encode(row);runtime_ref=ref(runtime_path,runtime_raw)
    manifest['original_M1_runtime']=dict(schema='grpo31_original_M1_private_runtime_extension_v1',admission=runtime_ref)
    records={str(startup_path):startup_raw,str(runtime_path):runtime_raw}
    original_metadata=prior.metadata
    def metadata(path,expected=None):
        if str(path) in records:
            raw=records[str(path)];spec=ref(path,raw);assert expected is None or spec['sha256']==expected;return raw,spec
        return original_metadata(Path(str(path)),expected)
    prior.metadata=metadata
    original_record=assembly.record
    def record(spec,cap=2**20):
        if spec['path'] in records:
            raw=records[spec['path']];assert len(raw)<=cap and ref(spec['path'],raw)==spec;return json.loads(raw)
        return original_record(spec,cap)
    assembly.record=record
    calls=[]
    # The unchanged original model/header builder is not called in this source-only task.
    # Public new assembly.build, its runtime authority gate, and current guard/union execute.
    assembly._startup_build=lambda given:calls.append(('original_builder_descriptor',given)) or copy.deepcopy(manifest)
    original_load=builder.load
    builder.load=lambda path,sha:prior if path==builder.PRIOR and sha==builder.PRIOR_SHA else assembly if path==helper.ASSEMBLY and sha==helper.ASSEMBLY_SHA else original_load(path,sha)
    original_current=helper.current;helper.current=lambda:builder
    try:
        result=helper.build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output)
        assert calls==[('original_builder_descriptor',startup_ref)]
        assert result['original_M1_runtime']['admission']==runtime_ref and result['private_actor_startup']['admission']==startup_ref
        inverse=copy.deepcopy(result);inverse['source_sha256']=manifest['source_sha256'];assert inverse==manifest
        prep=json.loads(read(helper.PREPARATION));assert all(result['source_sha256'].get(k)==v for k,v in prep['source_sha256'].items())
        assert result['command'][2]==str(ROOT/'benchmarks/.venv/bin/python')
        reject(lambda:helper.build_current_manifest(startup_ref,runtime_ref,manifest_id,port+1,output))
        reject(lambda:helper.build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output.with_name('other.json')))
        wrong_startup=copy.deepcopy(startup);wrong_startup['private_preparation']=dict(path=str(H/'grpo31-private-actor-megakernel-startup-resume-20261011-preparation-v1.json'),bytes=52966,sha256='d4611d6c08ade5f6b68200facdf48575db5362e27328c15a35e4373fb6499993')
        records[str(startup_path)]=encode(wrong_startup)
        reject(lambda:helper.build_current_manifest(ref(startup_path,records[str(startup_path)]),runtime_ref,manifest_id,port,output))
        records[str(startup_path)]=startup_raw
        wrong=copy.deepcopy(row);wrong['completion_token_cap']=128;records[str(runtime_path)]=encode(wrong)
        reject(lambda:helper.build_current_manifest(startup_ref,ref(runtime_path,records[str(runtime_path)]),manifest_id,port,output))
        records[str(runtime_path)]=runtime_raw
        # Physical final __main__ invokes the exact parser/build/write body; all new writes are RAM.
        memory=dict(records);directories=set();writes=[];native_os=helper.os;native_path=helper.Path
        class RAMPath(PurePosixPath):
            def resolve(self):return self
            def is_symlink(self):return False
            def exists(self):return str(self) in memory or str(self) in directories
            def lstat(self):
                if str(self) in directories:return SimpleNamespace(st_uid=os.getuid(),st_mode=0o40700)
                raw=memory[str(self)] if str(self) in memory else read(Path(str(self)))
                return SimpleNamespace(st_size=len(raw),st_mode=0o100600,st_uid=os.getuid())
            def read_bytes(self):return memory[str(self)] if str(self) in memory else read(Path(str(self)))
            def mkdir(self,mode):assert str(self)==str(output.parent) and mode==0o700 and not self.exists();directories.add(str(self))
        class Writer(io.BytesIO):
            def __enter__(self):return self
            def __exit__(self,*args):memory[str(output)]=self.getvalue();self.close()
            def fileno(self):return 777
        def opening(path,flags,mode):
            assert str(path)==str(output) and flags==os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW and mode==0o600
            writes.append(str(path));return 777
        helper.Path=RAMPath;helper.os=SimpleNamespace(getuid=os.getuid,open=opening,fdopen=lambda fd,mode:Writer(),fsync=lambda fd:None,
            O_WRONLY=os.O_WRONLY,O_CREAT=os.O_CREAT,O_EXCL=os.O_EXCL,O_NOFOLLOW=os.O_NOFOLLOW)
        saved=sys.argv;sys.argv=[helper.__file__,'--assemble','--startup-admission',str(startup_path),'--runtime-admission',str(runtime_path),'--manifest-id',manifest_id,'--port',str(port),'--output',str(output)]
        try:
            entry=ast.parse(read(Path(helper.__file__))).body[-1]
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                exec(compile(ast.Module(body=[entry],type_ignores=[]),helper.__file__,'exec'),dict(vars(helper),__name__='__main__'))
            created=json.loads(captured.getvalue());assert created['actor_launches']==0 and created['authority_issued'] is False
            assert writes==[str(output)] and json.loads(memory[str(output)])==result
        finally:helper.Path=native_path;helper.os=native_os;sys.argv=saved
    finally:helper.current=original_current
    return len(result['source_sha256'])

def wrapper_entry(runtime_proof):
    """Reuse only the frozen prelaunch fixture, replacing its RAM wrapper with this exact file."""
    path=H/(R+'proof-v1.py');text=read(path).decode()
    fn=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='prelaunch')
    source=ast.get_source_segment(text,fn)
    injection="""    start=source.index('        code = wrapper_bytes.decode()')
    end=source.index('        queue_review_path =',start)
    source=source[:start]+"        wrapper_path = H / (Q + 'wrapper-v1.py'); wrapper_bytes = read(wrapper_path)\\n"+source[end:]
    source=source.replace('dup=lambda fd: fd, fdopen=native_lock_open)', 'dup=lambda fd: fd, fdopen=native_lock_open, pidfd_open=lambda *args: (_ for _ in ()).throw(AssertionError("No PIDFD operation in proof")))')
"""
    before='    ns=dict(vars(proof),runtime=runtime,runtime_row=runtime_row)'
    assert source.count(before)==1;source=source.replace(before,injection+'    ns=dict(vars(proof),runtime=runtime,runtime_row=runtime_row,Q=Q)')
    namespace=dict(vars(runtime_proof),Q=P);namespace['read']=read;namespace['PINS']=PINS
    namespace['load']=load
    exec(compile(source,str(H/(P+'proof-v1.py'))+':new_physical_wrapper_fixture','exec'),namespace)
    return namespace['prelaunch'](load(H/(R+'runtime-v1.py')))

def main():
    assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.alarm(120);began=time.monotonic();audited=[0]
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','vllm','triton','transformers')
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(ROOT):
                mode,flags=args[1],args[2];writing=flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC) or mode and any(k in mode for k in 'wa+')
                if writing:assert path==OUT
                else:
                    assert path.suffix in ('.py','.json') and not path.is_relative_to(ROOT/'models')
                    size=path.stat().st_size;assert size<=2**21;audited[0]+=size;assert audited[0]<=32*2**20
    sys.addaudithook(audit)
    helper=load(H/(P+'helper-v1.py'));wrapper=load(H/(P+'wrapper-v1.py'));runtime_proof=load(H/(R+'proof-v1.py'))
    current=helper.current();assert current._compiled_source.replace('manifest = assembly.build(admission_spec,runtime_spec)','manifest = assembly.build(admission_spec)').replace('def build_current_manifest(admission_spec,runtime_spec):','def build_current_manifest(admission_spec):')==current._original_source
    current_wrapper=read(H/(P+'wrapper-v1.py')).decode();old=read(H/'grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v3.py').decode()
    guard="    require(Path(sys.executable).resolve() == Path('/usr/bin/python3').resolve()\n        and callable(getattr(os, 'pidfd_open', None)) and callable(getattr(signal, 'pidfd_send_signal', None)),\n        'System Python coordinator with original callable PIDFD cleanup APIs')\n"
    inverse=current_wrapper.replace(guard,'').replace('import signal\nimport sys\n','').replace(R+'parent-v1.py','grpo31-private-startup-command-recovery-resume-20261011-parent-v1.py').replace('9a508141ec2eaa36871a400a90c9ce2407c574e59f86c7bca862a9600e52cae9','a421e27b6b8afa876560cc5104dcd1a90eddf028ec4ace01bc2684f8a41577fe')
    assert inverse==old
    count=builder_entry(helper,runtime_proof);command=wrapper_entry(runtime_proof)
    saved=sys.argv
    try:
        for module in (helper,wrapper):
            sys.argv=[module.__file__]
            with contextlib.redirect_stdout(io.StringIO()) as captured:module.main()
            assert 'DEFAULT_OFF' in captured.getvalue()
        sys.argv=[wrapper.__file__,'--execute','--permit','/RAM/permit.json','--permit-sha','a'*64]
        original=wrapper.sys;wrapper.sys=SimpleNamespace(executable='/unknown/python',argv=sys.argv)
        try:reject(wrapper.main)
        finally:wrapper.sys=original
    finally:sys.argv=saved
    result=dict(schema='grpo31_original_M1_root_dispatch_CPU_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
        gates=['Whole current helper inverse: second runtime authority argument only; exact selected assembly pin',
            'Full real new assembly/current helper authority/source union; original model/header generation explicit descriptor',
            'Physical helper parser/body creates exactly one RAM sealed manifest with existing root refs; no authority/dispatch',
            'Whole wrapper inverse: new parent path/SHA and system-Python callable PIDFD preflight only',
            'Actual new physical wrapper argv→parent.run→lease.launch→owned command reaches pre-LAB-lock sentinel',
            'Existing complete runtime PREP/source map union/self pins; venv child/native sampler/body2048 unchanged',
            'Default-off entries and changed port/output/cap/interpreter/command/source/resource negatives reject'],
        negative_controls=NEG,reused_prelaunch_negative_scope='Five exact frozen runtime prelaunch controls retained; no numerical/replay rerun',
        approved_command=command,represented_manifest_source_count=count,source_and_metadata_pins=PINS,
        fixture_scope='Retained B dictionary/RAM root refs; actual source/authority/parser/assembly/queue/parent/lease/command execute. Unchanged original model/header generation is a declared descriptor; no actual current authority issued.',
        resource=dict(CPU_affinity=[43],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_read_bytes=audited[0],
            framework_GPU_model_header_DSO_archive_lock_service_queue_lease_actions=0),
        dispatch_ready=False,qualification=dict(actual_request=False,actual_graph_operands=False,calibration=False,fit=False,whole_GRPO_cycle=False,gain=False))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=len(result['gates']),negatives=NEG,resource=result['resource'])))
if __name__=='__main__':main()
