"""Bounded composed CPU proof. Native operations, model preflight and authority remain held."""
import ast
import builtins
import copy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import resource
import signal
import sys
import tempfile
import time
from types import ModuleType,SimpleNamespace

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-runtime-next-resume-20261011-'
E='grpo31-private-startup-entry-recovery-resume-20261011-'
C='grpo31-private-startup-command-recovery-resume-20261011-'
OUT=H/(P+'proof-v1.json');PINS={};READ=0;NEG=0

def read(path):
    global READ
    path=Path(path);info=path.stat();assert 0<info.st_size<=2**21
    raw=path.read_bytes();assert len(raw)==info.st_size
    READ+=len(raw);assert READ<=32*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return raw

def load(path):
    m=ModuleType('_M1_composed_CPU_proof');m.__file__=str(path)
    exec(compile(read(path),str(path),'exec'),vars(m));return m

def reject(call,kind=ValueError):
    global NEG
    try:call()
    except kind:NEG+=1;return
    raise AssertionError('Negative accepted')

def runtime_row(runtime,manifest,startup_ref):
    return dict(schema='grpo31_original_M1_private_runtime_admission_v1',root_authorized_once=True,
        diagnostic_only=True,phase='ACTING',episode_replay=False,policy_version='base',selected_layer=5,
        startup_admission=startup_ref,manifest_path=str(Path(manifest['resource_request']['artifact_root'])/'manifest.json'),
        capture_preparation=dict(path=str(runtime.CAPTURE_PREP),bytes=16156,sha256=runtime.CAPTURE_PREP_SHA),
        request_wall_seconds=30,completion_token_cap=2048,whole_GRPO_cycle_qualified=False,calibration_eligible=False,
        root_request_id=manifest['id']+'-M1-SYNTHETIC',original_operand=dict(path=str(runtime.OPERAND),bytes=54131,sha256=runtime.OPERAND_SHA),
        request_body_sha256=runtime.BODY_SHA,rendered_ID_policy='fresh_actual_native_before_request_receipt_same_issued_body_and_request_id')

def physical_worker(runtime):
    """Reuse exact old physical fixture; only new private authority metadata is represented."""
    proof=load(H/(E+'proof-v1.py'));proof.P=P;proof.raw=read
    fn=next(n for n in ast.parse(read(H/(E+'proof-v1.py'))).body if isinstance(n,ast.FunctionDef) and n.name=='physical')
    source=ast.get_source_segment(read(H/(E+'proof-v1.py')).decode(),fn)
    before="    if manifest_change:\n        manifest_change(manifest)"
    after="""    manifest['resource_request']['artifact_root']=str(manifest_path.parent)
    manifest['actor_argv']+=['--served-model-name','gemma-4-31b-it-qat-w4a16-ct']
    runtime_ref=dict(path=str(H/(P+'RAM-runtime-admission.json')),bytes=1,sha256='2'*64)
    runtime_record=runtime_row(runtime,manifest,admission_ref)
    manifest['original_M1_runtime']=dict(schema='grpo31_original_M1_private_runtime_extension_v1',admission=runtime_ref)
    if manifest_change:
        manifest_change(manifest)"""
    assert source.count(before)==1;source=source.replace(before,after)
    before='        if spec == admission_ref: return copy.deepcopy(admission)'
    after="        if spec == runtime_ref: return copy.deepcopy(runtime_record)\n"+before
    assert source.count(before)==1;source=source.replace(before,after)
    # runtime() reads its exact PREP from the real source packet, not a generic callback stub.
    source=source.replace("and 'run_worker' in namespace and not namespace.get('_proof_bound'):",
        "and 'private_activate' in code.co_names and 'runtime' in code.co_names and 'run_worker' in namespace and not namespace.get('_proof_bound'):")
    ns=dict(vars(proof),runtime=runtime,runtime_row=runtime_row)
    exec(compile(source,str(H/(P+'proof-v1.py'))+':physical_worker_fixture','exec'),ns)
    try:ns['physical'](H/(P+'worker-v1.py'))
    except proof.NativeExecReached:pass
    else:raise AssertionError('No actual native exec boundary')
    reject(lambda:ns['physical'](H/(P+'worker-v1.py'),mismatch=True))
    reject(lambda:ns['physical'](H/(P+'worker-v1.py'),manifest_change=lambda m:m['command'].__setitem__(3,str(H/(E+'worker-v1.py')))))

def prelaunch(runtime):
    """Real physical queue/parent/run/lease/command to sentinel before LAB lock."""
    proof=load(H/(C+'proof-v1.py'));proof.P=P;proof.read=read;proof.PINS=PINS
    paths=json.loads(read(H/(P+'parent-preparation-v1.json')))['source_sha256']
    proof.SOURCE_ALLOW={str(ROOT/k) for k in paths}
    proof.SOURCE_ALLOW.update(str(H/(P+x)) for x in ('parent-preparation-v1.json','preparation-v1.json'))
    text=read(H/(C+'proof-v1.py')).decode()
    fn=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='chain')
    source=ast.get_source_segment(text,fn)
    before="        memory[str(prep_path)] = prep_bytes\n        manifest['source_sha256'].update(prep['source_sha256'])"
    after="""        memory[str(prep_path)] = prep_bytes
        private_path=H/(P+'preparation-v1.json');private_bytes=read(private_path);private=json.loads(private_bytes)
        memory[str(private_path)]=private_bytes
        startup['private_preparation']=reference(private_path,private_bytes)
        memory[root_permit['startup_admission']['path']]=encoded(startup)
        root_permit['startup_admission']=reference(root_permit['startup_admission']['path'],encoded(startup))
        manifest['private_actor_startup']['admission']=root_permit['startup_admission']
        manifest['private_actor_startup']['preparation']=startup['private_preparation']
        manifest['private_actor_startup']['site_source']=private['packet']['site-v1.py']
        manifest['command'][3]=str(H/(P+'worker-v1.py'))
        runtime_path=H/(P+'RAM-runtime-admission.json')
        runtime_record=runtime_row(runtime,manifest,root_permit['startup_admission'])
        memory[str(runtime_path)]=encoded(runtime_record)
        manifest['original_M1_runtime']=dict(schema='grpo31_original_M1_private_runtime_extension_v1',admission=reference(runtime_path,memory[str(runtime_path)]))
        manifest['source_sha256'].update(prep['source_sha256'])"""
    assert source.count(before)==1;source=source.replace(before,after)
    before="        inverse = copy.deepcopy(manifest); inverse['source_sha256'] = json.loads(memory[str(MANIFEST)])['source_sha256']\n        assert inverse == json.loads(memory[str(MANIFEST)]), 'Only RAM source union differs from retained B'"
    after="        original_manifest=json.loads(memory[str(MANIFEST)])\n        assert manifest['actor_argv']==original_manifest['actor_argv'] and manifest['resource_request']==original_manifest['resource_request'], 'Original native argv/resources untouched in RAM authority clone'"
    assert source.count(before)==1;source=source.replace(before,after)
    source=source.replace("('WORKER_SHA' in code.co_names if new else '_original_authority' in code.co_names)",
                          "('runtime_support' in code.co_names and 'packet' in code.co_names if new else '_original_authority' in code.co_names)")
    ns=dict(vars(proof),runtime=runtime,runtime_row=runtime_row)
    exec(compile(source,str(H/(P+'proof-v1.py'))+':actual_prelaunch_fixture','exec'),ns)
    calls=ns['chain'](True)
    for change in (
        lambda m,p:m['command'].__setitem__(3,str(H/(E+'worker-v1.py'))),
        lambda m,p:m['source_sha256'].__setitem__(str((H/(P+'worker-v1.py')).relative_to(ROOT)),'0'*64),
        lambda m,p:m['resource_request'].__setitem__('timeout_stop_seconds',89),
        lambda m,p:m['resource_request'].__setitem__('cpu_threads',7),
        lambda m,p:p.__setitem__('exclusive_GPU0_queue_reservation_held_until_terminal',False)):
        reject(lambda change=change:ns['chain'](True,change))
    return next(c[1] for c in calls if c[0]=='approved_systemd_command')

def replay_controls(runtime):
    """Source-derived descriptors run real core callbacks; only the copy primitive is fake."""
    path=H/'grpo31-original-M1-capture-next-resume-20261011-proof-v1.py';text=read(path).decode()
    text=text.replace("    exec(compile(read(CORE), str(CORE), 'exec'), vars(core))","    core=runtime.capture_core()")
    text=text.replace("episode='K6'","episode='ORIGINAL_FIRST_ACTING_REQUEST'")
    before="        core.prepare(runner,batch,descriptor,True); mlp.forward(x)"
    after="""        native_id=runner._grpo_request_id_v5
        del runner._grpo_request_id_v5
        runner._grpo_v5_warmup_pending={native_id}
        assert core.prepare(runner,batch,descriptor,False) is None
        assert state['pending'] is None and not exports
        runner._grpo_v5_warmup_pending.clear()
        try:core.prepare(runner,batch,descriptor,False)
        except AttributeError:pass
        else:raise AssertionError('Unknown missing request identity silently skipped')
        runner._grpo_request_id_v5=native_id
        core.prepare(runner,batch,descriptor,True); mlp.forward(x)"""
    assert text.count(before)==1;text=text.replace(before,after)
    before="    output=HERE/(PREFIX+'proof-v1.json')\n    with output.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2);stream.write('\\n')"
    assert text.count(before)==1;text=text.replace(before,'    captured_result(result)')
    tree=ast.parse(text);tree.body=tree.body[:-1]
    results=[]
    ns=dict(__file__=str(path),__name__='_reused_capture_fixture',runtime=runtime,captured_result=results.append)
    exec(compile(tree,str(path)+':private_actual_request_scope_fixture','exec'),ns)
    ns['read']=read;ns['reads']=PINS
    with contextlib.redirect_stdout(io.StringIO()):ns['main']()
    assert len(results)==1 and results[0]['passed'] is True
    return dict(reused_gates=len(results[0]['gates']),reused_negative_controls=results[0]['negative_controls'])

def runtime_callbacks(runtime):
    """Actual runtime closures and one native HTTP-body helper, RAM collaborators only."""
    path=H/'grpo31-original-M1-capture-next-resume-20261011-proof-v1.py';text=read(path).decode()
    tree=ast.parse(text);tree.body=tree.body[:-1]
    ns=dict(__file__=str(path),__name__='_reused_runtime_descriptors')
    exec(compile(tree,str(path)+':descriptor_definitions','exec'),ns)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    setup=copy.deepcopy(main);setup.name='setup'
    setup.body=setup.body[:next(i for i,n in enumerate(setup.body) if isinstance(n,ast.Try))]
    setup.body.append(ast.Return(value=ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[])))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[setup],type_ignores=[])),':source_derived_descriptor_setup','exec'),ns)
    ns['read']=read;ns['reads']=PINS
    saved_modules={name:sys.modules.get(name) for name in ('torch','triton','triton.language')}
    saved=(runtime.content_read,runtime.create,runtime.urllib.request.urlopen,runtime.Path)
    try:
        fixture=ns['setup']();runner=fixture['runner'];torch=fixture['torch'];mlp=fixture['mlp'];x=ns['Tensor']((1,5376),'BF16',runner.device)
        x.tag='SYNTHETIC_SOURCE_DERIVED_NATIVE_REPLAY';sys.modules['torch']=torch
        root=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CALLBACKPROOF'
        manifest=dict(id='RESUMHEADPP1M1CALLBACKPROOF',resource_request=dict(artifact_root=str(root),ports=[18261]),
            actor_argv=['--served-model-name','gemma-4-31b-it-qat-w4a16-ct'],private_actor_startup=dict(admission={'SYNTHETIC_STARTUP':True}))
        row=runtime_row(runtime,manifest,manifest['private_actor_startup']['admission']);authority={'SYNTHETIC_RUNTIME':True}
        manifest['original_M1_runtime']=dict(admission=authority)
        native_id='chatcmpl-'+row['root_request_id'];runner._grpo_request_id_v5=native_id
        runner._grpo_request_receipt_v5=str(root/'resident'/'registered.json')
        capture_prep=json.loads(read(runtime.CAPTURE_PREP));operand=json.loads(read(runtime.OPERAND))
        def record(spec,cap=2**20):
            if spec==authority:return copy.deepcopy(row)
            if spec==row['capture_preparation']:return copy.deepcopy(capture_prep)
            if spec==row['original_operand']:return copy.deepcopy(operand)
            raise AssertionError('Undeclared RAM record')
        assembly=SimpleNamespace(record=record,manifest_gate=lambda path,runtime=False:(copy.deepcopy(manifest),None),ENV='M1_CPU_PROOF_MANIFEST')
        identity=runner._grpo31_resident_decode_startup_metadata
        ready=dict(runtime_admission=authority,actual_GPU_UUID_owner_join_verified=True,startup_identity={k:identity[k] for k in ('pid','start_ticks','boot_id','invocation_id','cgroup')})
        registered=dict(event='zero_adapter_request_registered',native_request_id=native_id,prompt_sha256='a'*64,prompt_token_count=399,
            pid=identity['pid'],boot_id=identity['boot_id'],invocation_id=identity['invocation_id'],policy_version='base',loaded_lora_adapter_ids=[])
        memory={str(root/'M1'/'owner-ready.json'):json.dumps(ready).encode(),runner._grpo_request_receipt_v5:json.dumps(registered).encode()}
        def content(path,before=None,cap=65536):
            raw=memory[str(path)];assert len(raw)<=cap;return raw
        def create(path,raw):
            key=str(path);assert key.startswith(str(root)+'/M1/')
            if key in memory:raise ValueError('Once-only RAM export')
            memory[key]=raw;return dict(path=key,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        runtime.content_read=content;runtime.create=create
        os.environ[assembly.ENV]=str(root/'manifest.json')
        state=runtime.install_capture(runner,assembly)
        descriptor=type('Descriptor',(),{})();descriptor.cg_mode=SimpleNamespace(name='FULL');descriptor.num_tokens=descriptor.num_reqs=descriptor.num_ubatches=1;descriptor.num_active_loras=0
        class Token:
            shape=(1,)
            def __init__(self,value,pointer):self.value=value;self.pointer=pointer
            def __getitem__(self,index):assert index==0;return self
            def item(self):return self.value
            def data_ptr(self):return self.pointer
        batch=SimpleNamespace(num_tokens=1,num_tokens_after_padding=1,req_ids=[native_id],input_ids=Token(123,9001),positions=Token(400,9002))
        runner.cudagraph_manager=SimpleNamespace(graphs={descriptor:object()})
        bad=copy.deepcopy(registered);bad['native_request_id']='wrong';memory[runner._grpo_request_receipt_v5]=json.dumps(bad).encode()
        reject(lambda:runtime.prepare_capture(runner,batch,descriptor,False))
        memory[runner._grpo_request_receipt_v5]=json.dumps(registered).encode()
        batch.positions.value=398;reject(lambda:runtime.prepare_capture(runner,batch,descriptor,False));batch.positions.value=400
        runtime.prepare_capture(runner,batch,descriptor,False);mlp.forward(x);runtime.finish_capture(runner,batch,descriptor,False)
        companion=json.loads(memory[str(root/'M1'/'native-M1.json')]);assert companion['metadata']['request']['prepared_token_witness']['position']==400
        assert companion['metadata']['device_flags_after_join']==[1,1] and companion['metadata']['represented_tensor_bytes']==150528
        class RAMPath(PurePosixPath):
            def resolve(self):return self
            def is_symlink(self):return False
            def lstat(self):return SimpleNamespace(st_mode=0o100600,st_uid=os.getuid(),st_size=len(memory[str(self)]))
        calls=[]
        class Response:
            status=200
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,cap):assert cap==1048577;return b'{"SYNTHETIC_NATIVE_RESPONSE":true}'
        def post(request,timeout):
            assert request.data==operand['request_body_utf8'].encode() and timeout==30
            assert request.get_header('X-request-id')==row['root_request_id'] and request.get_method()=='POST'
            calls.append(request.full_url);return Response()
        runtime.Path=RAMPath;runtime.urllib.request.urlopen=post
        del memory[str(root/'M1'/'owner-ready.json')]
        result=runtime.request_and_capture(assembly,None,None,identity,{'SYNTHETIC_WITNESS':True},manifest,RAMPath(str(root)))
        assert len(calls)==1 and result['raw_tensor_independent_hash_pass'] is False and result['calibration_eligible'] is False
        reject(lambda:runtime.request_and_capture(assembly,None,None,identity,{'SYNTHETIC_WITNESS':True},manifest,RAMPath(str(root))))
        assert len(calls)==1 and len(memory[str(root/'M1'/'native-M1.bin')])+len(memory[str(root/'M1'/'native-M1.json')])<=2**20
    finally:
        runtime.content_read,runtime.create,runtime.urllib.request.urlopen,runtime.Path=saved
        os.environ.pop('M1_CPU_PROOF_MANIFEST',None)
        for name,value in saved_modules.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value

def main():
    assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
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
    runtime=load(H/(P+'runtime-v1.py'));assembly=load(H/(P+'assembly-v1.py'));parent=load(H/(P+'parent-v1.py'))
    assert parent._inverse==parent._startup_compiled
    runtime.cleanup_API_preflight()
    original_os=runtime.os;runtime.os=SimpleNamespace()
    try:reject(runtime.cleanup_API_preflight)
    finally:runtime.os=original_os
    with tempfile.TemporaryDirectory(prefix='M1-content-proof-') as directory:
        path=Path(directory)/'record.json';path.write_bytes(b'{}\n');path.chmod(0o600);info=path.lstat()
        os.utime(path,ns=(info.st_atime_ns+100000,info.st_mtime_ns))
        assert runtime.content_read(path,info)==b'{}\n'
        reject(lambda:runtime.content_read(path,info,cap=2))
        path.chmod(0o644);reject(lambda:runtime.content_read(path));path.chmod(0o600)
        os.utime(path,ns=(info.st_atime_ns,info.st_mtime_ns+100000));reject(lambda:runtime.content_read(path,info))
        alias=Path(directory)/'alias';alias.symlink_to(path);reject(lambda:runtime.content_read(alias))
    operand=json.loads(read(runtime.OPERAND));assert PINS[str(runtime.OPERAND)]['sha256']==runtime.OPERAND_SHA
    fixture=dict(id='RESUMHEADPP1PROOF',resource_request=dict(artifact_root=str(ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1PROOF')),
        actor_argv=['--served-model-name','gemma-4-31b-it-qat-w4a16-ct'],private_actor_startup=dict(admission={'SYNTHETIC':True}))
    row=runtime_row(runtime,fixture,fixture['private_actor_startup']['admission']);fixture['original_M1_runtime']=dict(admission={'SYNTHETIC_RUNTIME':True})
    fake=SimpleNamespace(record=lambda ref,cap=2**20:operand if ref==row['original_operand'] else copy.deepcopy(row))
    runtime.admission(fake,fixture);body,raw=runtime.diagnostic_request_body(fake,fixture,row)
    assert raw==operand['request_body_utf8'].encode() and hashlib.sha256(raw).hexdigest()==runtime.BODY_SHA
    for name,value in (('completion_token_cap',128),('request_body_sha256','0'*64),('episode_replay',True),('calibration_eligible',True)):
        wrong=copy.deepcopy(row);wrong[name]=value
        reject(lambda wrong=wrong:runtime.admission(SimpleNamespace(record=lambda *args:wrong),fixture))
    a=parent.authority();assert a.ASSEMBLY==assembly._physical
    assert a._repaired_command_source.replace("'"+P+"worker-v1.py'","'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'")==a._original_command_source
    compile(assembly.activation_tree(),':M1_activation','exec');compile(assembly.worker_tree(),':M1_worker','exec')
    tree=assembly.route().private_runner_tree();compile(tree,':M1_runner','exec')
    assert {n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}.issuperset({'_m1_install_capture','_m1_prepare_capture','_m1_finish_capture'})
    physical_worker(runtime);command=prelaunch(runtime);replay=replay_controls(runtime);runtime_callbacks(runtime)
    saved=sys.argv
    try:
        for module in (assembly,parent):
            sys.argv=[module.__file__]
            with contextlib.redirect_stdout(io.StringIO()) as output:module.main()
            assert 'DEFAULT_OFF' in output.getvalue()
    finally:sys.argv=saved
    result=dict(schema='grpo31_original_M1_private_runtime_CPU_composition_proof_v1',passed=True,
        gates=['Whole original parent/math/native command inverse except named diagnostic/API/content seams',
        'Physical worker main→real assembly/model/TMP/env/actor namespace reaches native exec sentinel',
        'Physical queue wrapper main→actual parent.run→lease.launch→owned command reaches pre-LAB-lock sentinel',
        'Callable original PIDFD API preflight on system Python; no PIDFD operation called',
        'Atime-independent stable content identity and FD/path cap/mode/symlink negatives',
        'Exact original2048-body/seed/sampling/tool UTF8 preserved; fresh request header identity only',
        'Actual composed runner/activation globals and selected native MLP inverse compile',
        'Real core callbacks skip only known sampler warmup then require exact original ACTING token/owner/stream/graph witnesses',
        'Two copies/fan-in/once-only export and failed-resource retention with source-derived descriptors',
        'Actual runtime authorize/export/native request helper with exact UTF8, rendered receipt/owner token guards and no-repeat export; all I/O/primitive collaborators RAM',
        'Default-off parent/assembly inert; all actual authority/request/compiler/calibration gates held'],
        negative_controls=NEG,reused_capture_controls=replay,approved_command=command,source_and_metadata_pins=PINS,
        fixture_scope='Retained B dictionaries cloned in RAM only for new source/private authority identities. Model/header preflight, locks/process observations and new copy primitive are explicit descriptor collaborators; actual chain and predicates execute. Real original operand UTF8 is used. No native kernel/capture/HTTP executed.',
        before_LAB_lock_reservation_systemd=True,root_authority_issued=False,dispatch_ready=False,
        resource=dict(CPU_affinity=[43],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_read_bytes=audited[0],
            framework_GPU_service_queue_lease_actions=0,payload_header_DSO_archive_bytes=0),
        qualification=dict(actual_request=False,actual_graph_operands=False,numerical_calibration=False,fit=False,whole_GRPO_cycle=False,gain=False))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=len(result['gates']),negatives=NEG,resource=result['resource'])))

if __name__=='__main__':main()
