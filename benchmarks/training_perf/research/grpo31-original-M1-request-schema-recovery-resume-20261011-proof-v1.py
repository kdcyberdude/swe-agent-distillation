"""Bounded actual F metadata/protocol callback regression; every action is RAM."""
import ast
import contextlib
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
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-request-schema-recovery-resume-20261011-';R='grpo31-original-M1-owner-ready-recovery-resume-20261011-'
F=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11F';OUT=H/(P+'proof-v1.json');PINS={};NEG=0;READ=0

def read(path):
    global READ
    path=Path(path);before=path.stat();assert 0<before.st_size<=2**21
    raw=path.read_bytes();after=path.stat()
    assert len(raw)==before.st_size and (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    READ+=len(raw);assert READ<=32*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());return raw

def load(path):
    module=ModuleType('_M1_actual_request_protocol_source_proof');module.__file__=str(path)
    exec(compile(read(path),str(path),'exec'),vars(module));return module

def reject(call,kind=(ValueError,KeyError)):
    global NEG
    try:call()
    except kind:NEG+=1;return
    raise AssertionError('Negative accepted')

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
                    assert path.suffix in ('.py','.json','.md') and not path.is_relative_to(ROOT/'models')
                    size=path.stat().st_size;assert size<=2**21;audited[0]+=size;assert audited[0]<=32*2**20
    sys.addaudithook(audit)
    runtime=load(H/(P+'runtime-v1.py'));old=load(H/(R+'runtime-v1.py'))
    prep_module=load(H/(P+'prepare-v1.py'))
    actual={str(path):read(path) for path in prep_module.ACTUAL}
    manifest=json.loads(actual[str(F/'manifest.json')]);ready=json.loads(actual[str(F/'M1/owner-ready.json')])
    resident_path=F/'resident/resident-pp0-359610.json';resident=json.loads(actual[str(resident_path)])
    request_path=next(path for path in prep_module.ACTUAL if path.name.startswith('request-pp0-'))
    request=json.loads(actual[str(request_path)]);native_id=request['native_request_id']
    identity_path=F/'startup/resident-decode-startup-359610-16a0d926-5510-458c-b152-0d03b3cbc079.json';identity=json.loads(actual[str(identity_path)])
    added_manifest_sources={}
    for relative,sha in resident['installed_source_sha256'].items():
        path=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'/relative;pin=read(path)
        assert hashlib.sha256(pin).hexdigest()==sha
        key=str(path.relative_to(ROOT))
        if key not in manifest['source_sha256']:
            added_manifest_sources[key]=sha;manifest['source_sha256'][key]=sha
        else:assert manifest['source_sha256'][key]==sha
    authority=manifest['original_M1_runtime']['admission'];row=json.loads(actual[authority['path']])
    operand=json.loads(read(runtime.OPERAND));capture_prep=json.loads(read(runtime.CAPTURE_PREP))
    assert ready['startup_witness']==PINS[str(identity_path)] and ready['startup_identity']=={k:identity[k] for k in ('pid','start_ticks','boot_id','invocation_id','cgroup')}
    assert request['boot_id']!=identity['boot_id'] and native_id=='chatcmpl-'+row['root_request_id']+'-995bf615'
    # Actual installed ID allocator: extract just this definition, not vLLM imports.
    native=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    processor=read(native/'v1/engine/input_processor.py').decode()
    fn=next(n for n in ast.walk(ast.parse(processor)) if isinstance(n,ast.FunctionDef) and n.name=='assign_request_id')
    fn=copy.deepcopy(fn);fn.decorator_list=[];fn.args.args[0].annotation=None
    utils=read(native/'utils/__init__.py').decode()
    random_fn=next(n for n in ast.parse(utils).body if isinstance(n,ast.FunctionDef) and n.name=='random_uuid')
    random_ns=dict(uuid=SimpleNamespace(uuid4=lambda:SimpleNamespace(int=int('995bf615deadbeef',16))),MASK_64_BITS=(1<<64)-1)
    exec(compile(ast.Module(body=[random_fn],type_ignores=[]),':native_random_uuid','exec'),random_ns)
    assert random_ns['random_uuid']()=='995bf615deadbeef'
    ns=dict(envs=SimpleNamespace(VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=False),random_uuid=random_ns['random_uuid'],
        logger=SimpleNamespace(warning_once=lambda *args:None))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),':actual_native_ID_allocator','exec'),ns)
    allocated=SimpleNamespace(request_id='chatcmpl-'+row['root_request_id'],external_req_id=None);ns['assign_request_id'](allocated)
    assert allocated.request_id==native_id and allocated.external_req_id=='chatcmpl-'+row['root_request_id']
    reject(lambda:ns['assign_request_id'](allocated))
    for path in prep_module.PROTOCOL:read(path)
    activation=read(ROOT/'grpo_workstation_lab/adapters/vllm30_v2_activation_v5.py').decode()
    boot=next(n for n in ast.parse(activation).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BOOT_ID' for t in n.targets))
    activation_module=ModuleType('vllm30_v2_activation_v5');activation_module.secrets=SimpleNamespace(token_hex=lambda n:request['boot_id'] if n==8 else None)
    exec(compile(ast.Module(body=[boot],type_ignores=[]),':native_activation_nonce_assignment','exec'),vars(activation_module))
    hook_raw=read(ROOT/'grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v5.py').decode()
    boot_fn=next(n for n in ast.parse(hook_raw).body if isinstance(n,ast.FunctionDef) and n.name=='_boot_id')
    hook=ModuleType('vllm30_v2_resident_hook_v5');exec(compile(ast.Module(body=[boot_fn],type_ignores=[]),':actual_native_resident_nonce_getter','exec'),vars(hook))
    modules={k:sys.modules.get(k) for k in ('torch','vllm30_v2_activation_v5','vllm30_v2_resident_hook_v5')}
    sys.modules['torch']=ModuleType('torch');sys.modules['vllm30_v2_activation_v5']=activation_module;sys.modules['vllm30_v2_resident_hook_v5']=hook
    runner=SimpleNamespace(_grpo31_resident_decode_startup_metadata=copy.deepcopy(identity),_grpo_resident_identity_v5=copy.deepcopy(resident),
        _grpo_resident_receipt_v5=str(resident_path),_grpo_request_receipt_v5=str(request_path),_grpo_request_id_v5=native_id)
    memory=dict(actual);callbacks={};saved=(runtime.content_read,runtime.capture_core,runtime.create,runtime.Path,runtime.urllib.request.urlopen)
    old_saved=(old.content_read,old.capture_core)
    def content(path,before=None,cap=65536):
        raw=memory[str(path)];assert 0<len(raw)<=cap;return raw
    def install(runner,torch,**kwargs):callbacks.update(kwargs);return {}
    def record(spec,cap=2**20):
        if spec==authority:return copy.deepcopy(row)
        if spec==row['capture_preparation']:return copy.deepcopy(capture_prep)
        if spec==row['original_operand']:return copy.deepcopy(operand)
        raise AssertionError('Undeclared metadata collaborator')
    assembly=SimpleNamespace(record=record,manifest_gate=lambda path,runtime=False:(copy.deepcopy(manifest),None),ENV='M1_NATIVE_PROTOCOL_PROOF')
    class Token:
        shape=(1,)
        def __init__(self,value,pointer):self.value=value;self.pointer=pointer
        def __getitem__(self,index):assert index==0;return self
        def item(self):return self.value
        def data_ptr(self):return self.pointer
    batch=SimpleNamespace(req_ids=[native_id],input_ids=Token(123,9001),positions=Token(request['prompt_token_count']+1,9002))
    descriptor=object()
    try:
        runtime.content_read=content;runtime.capture_core=lambda:SimpleNamespace(install=install)
        old.content_read=content;old.capture_core=runtime.capture_core
        os.environ[assembly.ENV]=str(F/'manifest.json')
        old.install_capture(runner,assembly);old_authorize=callbacks['authorize_request']
        reject(lambda:old_authorize(runner,batch,descriptor))
        runtime.install_capture(runner,assembly);authorize=callbacks['authorize_request'];authorized=authorize(runner,batch,descriptor)
        assert authorized['native_request_id']==authorized['prepared_token_witness']['native_request_id']==native_id
        assert authorized['native_protocol']['kernel_boot_id']==identity['boot_id'] and authorized['native_protocol']['resident_activation_nonce']==request['boot_id']
        assert authorized['native_protocol']['resident_receipt']==PINS[str(resident_path)]
        assert authorized['prepared_token_witness']['source_join']['request_receipt']==PINS[str(request_path)]
        # Every changed protocol/ownership field rejected using the actual records.
        for key,value in [('native_request_id','chatcmpl-'+row['root_request_id']),('native_request_id',native_id[:-1]+'G'),
            ('native_request_id','chatcmpl-WRONG-995bf615'),('schema_version',2),('event','other'),('pid',359611),('invocation_id','0'*32),
            ('pp_rank',1),('boot_id',identity['boot_id']),('policy_version','candidate'),('loaded_lora_adapter_ids',[1]),
            ('lora_request',{}),('prompt_sha256','x'*64),('prompt_token_count',0),('resident_receipt_sha256','0'*64)]:
            bad=copy.deepcopy(request);bad[key]=value;memory[str(request_path)]=json.dumps(bad).encode()
            reject(lambda:authorize(runner,batch,descriptor))
        memory[str(request_path)]=actual[str(request_path)]
        for key,value in [('pid',359611),('boot_id','0'*16),('invocation_id','0'*32),('policy_version','candidate')]:
            bad=copy.deepcopy(resident);bad[key]=value;raw=(json.dumps(bad,sort_keys=True,separators=(',',':'))+'\n').encode()
            memory[str(resident_path)]=raw;changed=copy.deepcopy(request);changed['resident_receipt_sha256']=runtime.digest(raw)
            memory[str(request_path)]=json.dumps(changed).encode();reject(lambda:authorize(runner,batch,descriptor))
        for change in ('empty_sources','wrong_source','wrong_model_stat','wrong_model_header','wrong_geometry'):
            bad=copy.deepcopy(resident)
            if change=='empty_sources':bad['installed_source_sha256']={}
            elif change=='wrong_source':bad['installed_source_sha256']['model_executor/models/gemma4.py']='0'*64
            elif change=='wrong_model_stat':bad['checkpoint']['size_bytes']+=1
            elif change=='wrong_model_header':bad['checkpoint']['header_sha256']='0'*64
            else:bad['native_policy_geometry']['combined_token_ceiling']=1024
            resident_raw=(json.dumps(bad,sort_keys=True,separators=(',',':'))+'\n').encode()
            memory[str(resident_path)]=resident_raw;changed=copy.deepcopy(request);changed['resident_receipt_sha256']=runtime.digest(resident_raw)
            memory[str(request_path)]=json.dumps(changed).encode();reject(lambda:authorize(runner,batch,descriptor))
        memory[str(resident_path)]=actual[str(resident_path)];memory[str(request_path)]=actual[str(request_path)]
        nonce=activation_module.BOOT_ID;activation_module.BOOT_ID='0'*16;reject(lambda:authorize(runner,batch,descriptor));activation_module.BOOT_ID=nonce
        cached=runner._grpo_resident_identity_v5;runner._grpo_resident_identity_v5={};reject(lambda:authorize(runner,batch,descriptor));runner._grpo_resident_identity_v5=cached
        batch.req_ids=['other'];reject(lambda:authorize(runner,batch,descriptor));batch.req_ids=[native_id]
        batch.positions.value=request['prompt_token_count']-1;reject(lambda:authorize(runner,batch,descriptor));batch.positions.value=request['prompt_token_count']+1
        # Hypothetical future completed-copy metadata follows the unchanged core producer schema.
        metadata=dict(schema='grpo31_original_native_M1_once_capture_v1',request=authorized,selected_layer=5,startup_identity=identity,
            represented_tensor_bytes=150528,device_flags_after_join=[1,1],dummy_run=False,graph_mode='FULL')
        binary=dict(path=str(F/'M1/native-M1.bin'),bytes=150536,sha256='a'*64)
        companion=dict(schema='grpo31_original_M1_runtime_export_v1',runtime_admission=authority,metadata=metadata,binary=binary)
        future_raw=(json.dumps(companion,sort_keys=True,separators=(',',':'))+'\n').encode();memory[str(F/'M1/native-M1.json')]=future_raw
        response_raw=json.dumps(dict(id=allocated.external_req_id)).encode();posts=[];writes=[]
        class RAMPath(PurePosixPath):
            def resolve(self):return self
            def is_symlink(self):return False
            def lstat(self):
                assert str(self)==binary['path'];return SimpleNamespace(st_mode=0o100600,st_uid=os.getuid(),st_size=binary['bytes'])
        def create(path,raw):
            key=str(path);assert key in (str(F/'M1/owner-ready.json'),str(F/'M1/request-result.json')) and key not in memory
            memory[key]=raw;writes.append(key);return dict(path=key,bytes=len(raw),sha256=runtime.digest(raw))
        class Response:
            status=200
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,cap):assert cap==1048577;return response_raw
        def post(request,timeout):
            assert timeout==30 and request.get_method()=='POST' and request.data==operand['request_body_utf8'].encode()
            assert request.get_header('X-request-id')==row['root_request_id'];posts.append(request.full_url);return Response()
        runtime.Path=RAMPath;runtime.create=create;runtime.urllib.request.urlopen=post
        del memory[str(F/'M1/owner-ready.json')]
        result=runtime._request_and_capture(assembly,None,None,identity,ready['startup_witness'],manifest,RAMPath(str(F)))
        assert len(posts)==1 and result['calibration_eligible'] is result['whole_GRPO_cycle_qualified'] is False
        assert len(future_raw)+binary['bytes']<=2**20 and len(future_raw)<=65536
        assert len(writes)==2 and result['raw_tensor_independent_hash_pass'] is False
        def attempt(changed):
            memory.pop(str(F/'M1/owner-ready.json'),None);memory.pop(str(F/'M1/request-result.json'),None)
            memory[str(F/'M1/native-M1.json')]=(json.dumps(changed,sort_keys=True,separators=(',',':'))+'\n').encode()
            return runtime._request_and_capture(assembly,None,None,identity,ready['startup_witness'],manifest,RAMPath(str(F)))
        for key,value in [('represented_tensor_bytes',150527),('device_flags_after_join',[1,0]),('dummy_run',True),('graph_mode','NONE')]:
            changed=copy.deepcopy(companion);changed['metadata'][key]=value;reject(lambda:attempt(changed))
        for key,value in [('native_request_id',allocated.external_req_id),('body_sha256','0'*64),('rendered_prompt_ids_sha256','0'*64)]:
            changed=copy.deepcopy(companion);changed['metadata']['request'][key]=value;reject(lambda:attempt(changed))
        changed=copy.deepcopy(companion);changed['metadata']['request']['native_protocol']['kernel_boot_id']='wrong';reject(lambda:attempt(changed))
        changed=copy.deepcopy(companion);changed['metadata']['request']['prepared_token_witness']['source_join']['staged_runner_sha256']='0'*64;reject(lambda:attempt(changed))
        response_raw=json.dumps(dict(id=native_id)).encode();reject(lambda:attempt(copy.deepcopy(companion)))
    finally:
        runtime.content_read,runtime.capture_core,runtime.create,runtime.Path,runtime.urllib.request.urlopen=saved
        old.content_read,old.capture_core=old_saved;os.environ.pop(assembly.ENV,None)
        for name,value in modules.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    # Source and physical entry guards are unchanged except new provider identities.
    inverse=runtime._compiled_request_source
    for before,after in reversed(runtime._changes):inverse=inverse.replace(after,before)
    assert inverse==runtime._original_request_source
    assert runtime.capture_core()._original_source==old.capture_core()._original_source
    old_assembly=read(H/(R+'assembly-v1.py'));new_assembly=read(H/(P+'assembly-v1.py'))
    assert new_assembly.decode().replace(P,R)==old_assembly.decode()
    assert read(H/(P+'parent-v1.py')).decode().replace(P,R)==read(H/(R+'parent-v1.py')).decode()
    for name in ('worker-v1.py','site-v1.py'):
        assert read(H/(P+name)).decode().replace(P,R).replace(runtime.digest(new_assembly),runtime.digest(old_assembly))==read(H/(R+name)).decode()
    inherited=load(H/'grpo31-original-M1-runtime-next-resume-20261011-proof-v1.py');inherited.P=P;inherited.read=read;inherited.PINS=PINS
    inherited.physical_worker(runtime);command=inherited.prelaunch(runtime)
    prep=json.loads(read(H/(P+'preparation-v1.json')));parent=json.loads(read(H/(P+'parent-preparation-v1.json')))
    for spec in prep['packet'].values():assert read(spec['path']) and PINS[spec['path']]==spec
    for path,sha in json.loads(read(H/(R+'parent-preparation-v1.json')))['source_sha256'].items():assert parent['source_sha256'][path]==sha
    saved_argv=sys.argv
    try:
        for name in ('runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py'):
            target=load(H/(P+name));sys.argv=[target.__file__]
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                if hasattr(target,'main'):target.main()
                else:exec(compile(read(H/(P+name)),str(H/(P+name)),'exec'),dict(__name__='__main__',__file__=str(H/(P+name))))
            assert 'DEFAULT_OFF' in stream.getvalue()
    finally:sys.argv=saved_argv
    result=dict(schema='grpo31_original_M1_actual_native_request_schema_CPU_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
        gates=['Actual F request/resident/startup/ready/manifest/authority dictionaries; original callback rejection reproduced',
            'Actual installed assign_request_id primary definition reproduces F internal suffix and external ID',
            'Actual native BOOT_ID assignment/_boot_id getter prove activation nonce distinct from kernel UUID',
            'Real nested install_capture authorize joins actual F rows to live descriptor cache/nonce and prepared internal ID',
            'Canonical request filename/resident completed content hash/BASE PP0/no-adapter/model/source authority joins',
            'Hypothetical complete-copy companion follows unchanged core schema; actual parent request-result callback validates internal versus external ID',
            'All represented original POST/body/cap/seed/once-export/source-stat predicates retained; changed identity/protocol and capture fields rejected',
            'Whole request source inverse has only three declared protocol substitutions; compiler/core native arithmetic unchanged',
            'New assembly/parent/worker/site identity-only inverses; actual physical worker and pre-LAB parent guards reach RAM sentinels',
            'Full predecessor source map retained; native protocol imports/actual fixture metadata included; default-off and every quality/runtime gate held'],
        negative_controls=NEG,inherited_negative_controls=inherited.NEG,approved_command=command,source_and_metadata_pins=PINS,prospective_source_only_manifest_additions=added_manifest_sources,
        fixture_scope='Actual retained F native metadata. Fake live cached state, native nonce source collaborator, prepared tokens/pointers, HTTP response and completed-capture companion explicitly RAM-only. No actual capture success inferred.',
        resource=dict(CPU_affinity=[43],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_read_bytes=audited[0],framework_GPU_payload_header_DSO_archive_lock_service_queue_lease_actions=0),
        dispatch_ready=False,qualification=dict(actual_request=False,actual_operands=False,calibration=False,fit=False,wholecycle=False,gain=False))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=len(result['gates']),negatives=NEG,resource=result['resource'])))

if __name__=='__main__':main()
