"""Source-only M2 actor composition; actual native fit and graph are held."""
import ast
import builtins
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
from types import ModuleType, SimpleNamespace as NS

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-K6-native-M2-actor-prep-resume-20261011-'
OUT=H/(P+'proof-v1.json');PINS={};READ=[0];NEG=[]

def raw(path):
    path=Path(path);info=path.stat();assert 0<info.st_size<=2**21
    value=path.read_bytes();assert len(value)==info.st_size
    PINS[str(path)]=dict(path=str(path),bytes=len(value),sha256=hashlib.sha256(value).hexdigest());return value

def load(path):
    module=ModuleType('_source_M2');module.__file__=str(path)
    exec(compile(raw(path),str(path),'exec'),vars(module));return module

def rejects(label,fn):
    try:fn()
    except (ValueError,KeyError,TypeError,AssertionError):NEG.append(label);return
    raise AssertionError('Missing rejection: '+label)

def encoded(value):return (json.dumps(value,sort_keys=True)+'\n').encode()
def reference(path,value):return dict(path=str(path),bytes=len(value),sha256=hashlib.sha256(value).hexdigest())

def pair(runtime):
    worker=runtime.deferred_caller();operands=raw(worker.OPERANDS);bodies=worker.bodies(operands)
    reused=load(H/'grpo31-original-K6-native-M2-prep-resume-20261011-proof-v1.py');RAMPath=reused.RAMPath
    original_open=RAMPath.open
    def opened(path,mode):
        stream=original_open(path,mode);stream.fileno=lambda:91;return stream
    RAMPath.open=opened
    ident='RESUMHEADPP1M2PAIR';owner=dict(unit='grpo-lab-'+ident.lower()+'.service',main_pid=17,main_start_ticks=123,invocation_id='a'*32,control_group='/owned')
    manifest=dict(id=ident,unit=owner['unit'],actor_argv=runtime.core().actor_argv(ident,18799),resource_request=dict(ports=[18799]),native_M2_root_binding=dict(single_M1_observer_disabled=True,original_K6_indices=[0,1],policy_version='base'))
    value=encoded(manifest);path=ROOT/'grpo_workstation_lab/experiments'/ident/'manifest.json';ref=reference(path,value)
    RAMPath.files={str(path):value,str(worker.OPERANDS):operands};RAMPath.dirs=set();RAMPath.opens=[]
    worker.Path=RAMPath;worker.ROOT=RAMPath(str(ROOT));worker.OPERANDS=RAMPath(str(worker.OPERANDS));sent=[];modes=[]
    saved_urlopen=worker.urllib.request.urlopen;saved_import=builtins.__import__
    def urlopen(req,timeout):
        assert req.method=='POST' and timeout==30 and req.full_url=='http://127.0.0.1:18799/v1/chat/completions'
        i=bodies.index(req.data);sent.append(i);assert req.headers['X-request-id']==ident+'-K6-'+str(i)
        response=encoded(dict(id='chatcmpl-'+ident+'-K6-'+str(i),choices=[dict(token_ids=[i+1])],prompt_token_ids=[10,20]))
        class Response:
            status=200
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def read(self,n):assert n==2**21+1;return response
        return Response()
    def importing(name,*a,**kw):
        if name=='os':return NS(fchmod=lambda fd,mode:modes.append((fd,mode)))
        return saved_import(name,*a,**kw)
    worker.urllib.request.urlopen=urlopen;builtins.__import__=importing
    out=RAMPath(str(path.parent/'native-M2-first-two'))
    try:
        result=worker.run_pair(manifest,ref,owner,None,None,owner_gate=lambda:dict(owner),output=out)
        assert sorted(sent)==[0,1] and modes==[(91,0o600),(91,0o600)]
        assert [r['attempt_index'] for r in result['rows']]==[0,1] and all(r['POST_attempts']==1 and r['status']=='HTTP_completed_unqualified' and r['native_prompt_token_count']==2 for r in result['rows'])
        assert result['native_M2_sampled_rows_verified'] is None and result['performance_gain_qualified'] is False
        rejects('no repeated original POST output',lambda:worker.run_pair(manifest,ref,owner,None,None,owner_gate=lambda:dict(owner),output=out))
    finally:worker.urllib.request.urlopen=saved_urlopen;builtins.__import__=saved_import
    return dict(original_bodies_once=True,actual_caller_native_render_after_POST=True,response_mode_0600=True,output_order=[0,1],no_native_batch_claim=True)

def cache(runtime):
    runner=NS(vllm_config=NS(scheduler_config=NS(max_num_seqs=2,max_num_batched_tokens=1024,async_scheduling=False),model_config=NS(max_model_len=32768),cache_config=NS(kv_cache_memory_bytes=4831838208)),kv_cache_config=NS(num_blocks=1843,kv_cache_groups=[NS(layer_names=['model.layers.0'],kv_cache_spec=NS(block_size=32,page_size_bytes=2621440))],kv_cache_tensors=[NS(size=4000000000)]))
    saved_os,saved_Path=runtime.os,runtime.Path;record=[]
    class Stream(io.BytesIO):
        def fileno(self):return 91
        def __exit__(self,*a):record.append(self.getvalue());self.close()
    runtime.os=NS(getpid=lambda:17,environ=dict(INVOCATION_ID='a'*32,GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST='/RAM/manifest.json'),O_CREAT=1,O_EXCL=2,O_WRONLY=4,O_NOFOLLOW=8,open=lambda path,flags,mode:91,fdopen=lambda fd,mode:Stream(),fsync=lambda fd:None)
    try:
        runtime.native_cache_witness(runner);runtime.native_cache_witness(runner)
        assert len(record)==1 and json.loads(record[0])['actual_free_pool_blocks'] is None and json.loads(record[0])['actual_fit_qualified'] is False
        del runner._native_M2_cache_exported;runner.vllm_config.scheduler_config.max_num_seqs=1;rejects('actual cache maxseq1',lambda:runtime.native_cache_witness(runner))
        runner.vllm_config.scheduler_config.max_num_seqs=2;runner.kv_cache_config.kv_cache_tensors[0].size=4831838209;rejects('actual cache exceeds original pool',lambda:runtime.native_cache_witness(runner))
    finally:runtime.os=saved_os;runtime.Path=saved_Path
    return dict(actual_descriptor_export_once=True,pool_unchanged=True,free_pages_and_fit_unknown=True)

def startup_guard():
    """Actual installed one-maxlen startup check; both supported group layouts."""
    cap=load(H/'grpo31-original-K6-native-M2-prep-resume-20261011-capacity-v1.py')
    module=cap.native();n=vars(module)
    try:
        config=json.loads(raw(cap.CONFIG))['text_config'];text=NS(**config);specs={}
        for i,kind in enumerate(config['layer_types']):
            layer=n['gemma4_layer_config'](text,i);cls=n['FullAttentionSpec'] if kind=='full_attention' else n['SlidingWindowSpec']
            kwargs=dict(block_size=16,num_kv_heads=layer.num_key_value_heads,head_size=layer.head_dim,dtype='bfloat16')
            if kind!='full_attention':kwargs['sliding_window']=config['sliding_window']
            specs['model.layers.%d.self_attn.attn'%i]=cls(**kwargs)
        cfg=NS(model_config=NS(max_model_len=32768,hf_config=NS(model_type='gemma4')),parallel_config=NS(pipeline_parallel_size=1,decode_context_parallel_size=1),scheduler_config=NS(max_num_seqs=2,max_num_batched_tokens=1024,async_scheduling=False),use_v2_model_runner=True,speculative_config=None,attention_config=NS(hisparse_config=None),cache_config=NS(get_resolved_kv_cache_layout=lambda:NS(is_block_outermost=True)))
        source_path=cap.V/'config/vllm.py';source=raw(source_path).decode();cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='VllmConfig')
        selected=[copy.deepcopy(x) for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ('max_concurrent_batches','max_in_flight_tokens')]
        for fn in selected:fn.decorator_list=[]
        ns={};exec(compile(ast.Module(body=selected,type_ignores=[]),str(source_path)+':native_integer_properties','exec'),ns)
        cfg.max_concurrent_batches=ns['max_concurrent_batches'](cfg);cfg.max_in_flight_tokens=ns['max_in_flight_tokens'](cfg)
        assert cfg.max_concurrent_batches==1 and cfg.max_in_flight_tokens==1024
        n['format_gib']=lambda b:str(b/2**30)
        cap.definitions(cap.V/'v1/core/kv_cache_utils.py',('max_memory_usage_bytes','estimate_max_model_len','_check_enough_kv_cache_memory','check_enough_kv_cache_memory'),n)
        rows={}
        for layout in ('uniform_page','block_outermost_packed'):
            groups=n['_get_kv_cache_groups_uniform_page_size'](n['unify_kv_cache_spec_page_size'](specs)) if layout=='uniform_page' else n['_get_packed_kv_cache_groups'](cfg,specs)
            n['get_kv_cache_groups']=lambda cfg,specs:groups
            n['check_enough_kv_cache_memory'](cfg,specs,cap.POOL)
            needed=n['max_memory_usage_bytes'](cfg,specs.values());null_block=n['_pool_bytes_per_block'](groups)
            rows[layout]=dict(native_startup_check_passed=True,needed_single_maxlen_bytes=needed,reserved_null_block_bytes=null_block,available_after_null_block_bytes=cap.POOL-null_block,headroom_bytes=cap.POOL-null_block-needed,grouped_one_request_bytes=n['_max_memory_usage_bytes_from_groups'](cfg,groups))
            rejects('native startup insufficient pool '+layout,lambda:n['check_enough_kv_cache_memory'](cfg,specs,needed+null_block-1))
        return dict(source_derived_only=True,max_num_seqs=2,max_model_len=32768,max_num_batched_tokens=1024,max_in_flight_tokens=cfg.max_in_flight_tokens,native_KV_pool_bytes=cap.POOL,actual_layout_unearned=True,layouts=rows,does_not_certify_two_full_context_requests_or_actual_fit=True)
    finally:sys.modules.pop(module.__name__,None)

def sampler(runtime):
    original,changed=runtime.sampler_source(raw(runtime.TAP))
    sys.path.insert(0,str(runtime.ADAPTERS))
    for name in ('live_sampler_density_capture_v1','live_sampler_binding_v1','vllm30_capture_tap_v1','vllm30_v2_natural4_warmup_v1'):
        leaf=ModuleType(name);path=runtime.ADAPTERS/(name+'.py');leaf.__file__=str(path)
        exec(compile(raw(path),str(path),'exec'),vars(leaf));sys.modules[name]=leaf
    module=ModuleType('vllm30_v2_capture_tap_v2');module.__file__=str(runtime.TAP)
    exec(compile(changed,str(runtime.TAP)+':M2_fixture','exec'),vars(module))
    writes=[];joins=[]
    module._write=lambda kind,request,position,row:writes.append(copy.deepcopy(row))
    module._native_M2_cache_witness=lambda runner:joins.append('cache_scalar')
    params=dict(n=1,logprobs=1,temperature=1.,top_p=1.,top_k=0,min_p=0.,presence_penalty=0.,frequency_penalty=0.,repetition_penalty=1.)
    runner=NS(is_last_pp_rank=True,speculator=None,num_speculative_steps=0,adaptive_verification=None,batch_sharder=None,
        vllm_config=NS(parallel_config=NS(enable_dbo=False,use_ubatching=False),scheduler_config=NS(async_scheduling=False)))
    requests=[NS(req_id='native-'+str(i),sampling_params=NS(**params,seed=2026092900+i),prompt_token_ids=[4,5,6]) for i in range(2)]
    for request in requests:module.register(runner,request)
    states=NS(temperature=NS(np=[1.,1.]),top_p=NS(np=[1.,1.]),top_k=NS(np=[10,10]),min_p=NS(np=[0.,0.]),num_logprobs=[1,1],vocab_size=10,seeds=NS(np=[2026092900,2026092901]),seeds_set=[True,True])
    runner.sampler=NS(sampling_states=states,penalties_state=NS(use_penalty=[False,False]),needs_logits_processing=[False,False],trace_replay_state=None,logprobs_mode='raw_logprobs')
    class Scalar:
        def __init__(self,n):self.n=n
        def item(self):return self.n
    class Tokens:
        def __getitem__(self,key):return Scalar([7,8][key[0]])
    runner.req_states=NS(req_id_to_index={'native-0':0,'native-1':1},total_len=NS(gpu=[Scalar(4),Scalar(4)]),prompt_len=NS(np=[3,3]),all_token_ids=NS(gpu=Tokens()))
    batch=NS(req_ids=['native-0','native-1'],num_draft_tokens=0,has_structured_output_reqs=False,idx_mapping_np=[0,1])
    output=NS(copy_event=NS(synchronize=lambda:joins.append('original_copy_join')),num_sampled_tokens_np=NS(tolist=lambda:[1,1]),sampled_token_ids=NS(tolist=lambda:[[7],[8]]),logprobs_tensors=NS(logprob_token_ids=[[7],[8]],logprobs=[[-1.],[-2.]]))
    module.capture_postprocess(runner,batch,output,None)
    assert joins==['original_copy_join','cache_scalar'] and len(writes)==2
    assert [(r['row'],r['native_M2_slot'],r['native_M2_seed'],r['native_M2_sampler_step'],r['native_batch_rows']) for r in writes]==[(0,0,2026092900,1,2),(1,1,2026092901,1,2)]
    assert [r['sampled_token_id'] for r in writes]==[7,8] and [r['raw_model_logprob'] for r in writes]==[-1.,-2.]
    states.seeds.np[0]=2026092901;rejects('wrong native seed/slot',lambda:module.capture_postprocess(runner,batch,output,None));states.seeds.np[0]=2026092900
    states.seeds_set[0]=False;rejects('unset native request seed',lambda:module.capture_postprocess(runner,batch,output,None));states.seeds_set[0]=True
    batch.idx_mapping_np=[1,0];rejects('swapped request slots',lambda:module.capture_postprocess(runner,batch,output,None));batch.idx_mapping_np=[0,1]
    wrong=copy.deepcopy(requests[0]);wrong.req_id='other';wrong.sampling_params.seed=2;rejects('non-original seed',lambda:module.register(runner,wrong))
    return dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),compiled_sha256=hashlib.sha256(changed.encode()).hexdigest(),two_committed_rows=True,original_copy_join_before_metadata=True)

def prelaunch(parent):
    """Actual run/permit/lease.launch/owned command, before actual lock open."""
    memory={};calls=[];writes=[];prep=json.loads(raw(parent.PREPARATION));prep['source_proof_passed']=True
    memory[str(parent.PREPARATION)]=encoded(prep)
    def put(name,value):
        path=H/(P+'RAM-'+name+'.json');memory[str(path)]=encoded(value);return reference(path,memory[str(path)])
    native=json.loads(raw(Path(prep['native_library_hash']['path'])))
    for name in ('root_current_boot_authority_review','native_library_hash'):
        spec=prep[name];memory[spec['path']]=raw(Path(spec['path']));assert reference(spec['path'],memory[spec['path']])==spec
    review=put('review',dict(source_review_passed=True,reviewed_source_sha256=prep['source_sha256']))
    startup=put('startup',dict(root_native_library=dict(path=native['path'],stat=native['stat'],sha256=native['sha256'])))
    manifest_id='RESUMHEADPP1M2SOURCE';out=ROOT/'grpo_workstation_lab/experiments'/manifest_id;manifest_path=out/'manifest.json'
    worker=prep['packet']['worker-v1.py'];runtime=load(H/(P+'runtime-v1.py'))
    manifest=dict(id=manifest_id,unit='grpo-lab-'+manifest_id.lower()+'.service',actor_argv=runtime.core().actor_argv(manifest_id,18799),
        command=['/usr/bin/env','--chdir='+str(ROOT),str(ROOT/'benchmarks/.venv/bin/python'),worker['path'],'--worker','--manifest',str(manifest_path)],
        private_actor_startup=dict(admission=startup),source_sha256=dict(prep['source_sha256']),
        resource_request=dict(gpu_uuids=[parent.GPU_UUID],physical_gpu_indices=[0],ports=[18799],cpu_threads=2,host_ram_peak_gib_estimate=49,host_ram_reserve_gib=0,docker_slots=0,disk_free_min_gib=50,per_gpu_peak_vram_gib_estimate=27.85,per_gpu_reserve_gib=2,disk_output_quota_gib=16,timeout_seconds=180,timeout_stop_seconds=90,artifact_root=str(out)))
    manifest['source_sha256'][str(parent.PREPARATION.relative_to(ROOT))]=hashlib.sha256(memory[str(parent.PREPARATION)]).hexdigest()
    manifest['source_sha256'][str(Path(worker['path']).relative_to(ROOT))]=worker['sha256'];memory[str(manifest_path)]=encoded(manifest)
    lease_ref=put('lease',dict(root_authorized_once=True,GPU_indices=[0],GPU_UUIDs=[parent.GPU_UUID],ports=[18799],child_CPU_affinity=[0,1],exclusive_GPU0_queue_reservation_held_until_terminal=True))
    plan=dict(schema='grpo31_private_startup_parent_root_admission_v1',root_authorized_once=True,source_review_passed=True,parent_preparation=reference(parent.PREPARATION,memory[str(parent.PREPARATION)]),resource_limits=prep['future_root_resource_limits'],child_CPU_affinity=[0,1],parent_CPU_affinity=43,exclusive_GPU0_queue_reservation_held_until_terminal=True,independent_parent_review=review,startup_admission=startup,sealed_manifest=reference(manifest_path,memory[str(manifest_path)]),root_current_boot_authority_review=prep['root_current_boot_authority_review'],native_library_hash=prep['native_library_hash'],lease_and_availability_authority=lease_ref,port=18799)
    permit=put('permit',plan);memory['/proc/sys/kernel/random/boot_id']=(parent.BOOT+'\n').encode()
    class BeforeLock(BaseException):pass
    class RAMPath(PurePosixPath):
        def resolve(self):return self
        def is_symlink(self):return False
        def is_file(self):return str(self) in memory or Path(str(self)).is_file()
        def stat(self):
            if str(self)==native['path']:
                a=native['stat'];return NS(st_dev=a[0],st_ino=a[1],st_size=a[2],st_mtime_ns=a[3])
            return NS(st_size=len(self.read_bytes()))
        def read_bytes(self):
            if str(self) in memory:return memory[str(self)]
            assert self.suffix in ('.py','.json','.md') and not str(self).startswith(str(ROOT/'models'))
            return raw(Path(str(self)))
        def read_text(self):return self.read_bytes().decode()
        def mkdir(self,**kwargs):calls.append('RAM_mkdir')
        def open(self,mode):
            assert mode=='a+' and calls[-1]=='RAM_mkdir' and 'actual_owned_command' in calls
            calls.append('before_LAB_lock');raise BeforeLock()
    original_authority=parent.authority
    def authority():
        a=original_authority();a._command_prior.Path=RAMPath;original_load=a.load
        def select(path,digest):
            module=original_load(Path(str(path)),digest)
            if str(path)==str(a.PRIOR):module.Path=RAMPath
            if str(path)==str(a.ASSEMBLY):
                # Only original model/header/source preflight is unavailable in this descriptor proof.
                # Its guard is retained unchanged and mandatory in actual execution.
                module.manifest_gate=lambda path:(copy.deepcopy(manifest),None)
            return module
        a.load=select;original_command=a.owned_startup_command
        def command(m,cpus):
            argv=original_command(m,cpus)
            for token in ('--property=RuntimeMaxSec=180','--property=TimeoutStopSec=90','--property=KillMode=control-group','--property=Restart=no','--property=MemorySwapMax=0','--setenv=OMP_NUM_THREADS=2','--setenv=MKL_NUM_THREADS=2','--setenv=OPENBLAS_NUM_THREADS=2'):assert token in argv
            assert argv[-len(m['command']):]==m['command'];calls.append('actual_owned_command');return argv
        a.owned_startup_command=command;return a
    parent.authority=authority;parent.Path=RAMPath;parent.PREPARATION=RAMPath(str(parent.PREPARATION))
    parent.os=NS(sched_getaffinity=lambda pid:{43});parent.signal=NS(ITIMER_REAL=0,setitimer=lambda *a:None)
    original_own=parent.ownership
    def ownership():
        own=original_own();own.create=lambda path,row:writes.append((str(path),copy.deepcopy(row)));return own
    parent.ownership=ownership
    saved_exec=builtins.exec
    def collaborator(code,namespace=None,local=None):
        result=saved_exec(code,namespace,local)
        if namespace and namespace.get('__file__')==str(parent.LEASE) and 'launch' in namespace:
            namespace['Path']=RAMPath;namespace['LOCK']=RAMPath('/RAM/LAB/lock')
        return result
    builtins.exec=collaborator
    try:
        try:parent.run(permit)
        except BeforeLock:pass
        else:raise AssertionError('Actual lock boundary not reached')
    finally:builtins.exec=saved_exec
    assert calls==['actual_owned_command','RAM_mkdir','before_LAB_lock']
    assert len(writes)==2 and writes[-1][1]['owner'] is None and writes[-1][1]['unknown_owner_never_signaled'] is True
    assert writes[-1][1]['terminal_cleanup_verified'] is False
    return calls

def main():
    assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.alarm(120);started=time.monotonic()
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','vllm','triton','transformers')
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0])).absolute();flags=args[2];mode=args[1]
            if path.is_relative_to(ROOT):
                if flags&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC) or mode and any(c in mode for c in 'wa+'):
                    assert path==OUT
                else:
                    assert path.suffix in ('.py','.json','.md') and (not path.is_relative_to(ROOT/'models') or path==ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json')
                    n=path.stat().st_size;assert n<=2**21;READ[0]+=n;assert READ[0]<=64*2**20
    sys.addaudithook(audit)
    runtime=load(H/(P+'runtime-v1.py'));parent=load(H/(P+'parent-v1.py'));assembly=load(H/(P+'assembly-v1.py'))
    s=sampler(runtime);pair_result=pair(runtime);cache_result=cache(runtime);startup_result=startup_guard();caller=runtime.deferred_caller()
    assert caller.bodies(raw(caller.OPERANDS)) and caller.BODY_SHAS==('2a0747b8d6a70d9bc489ac86311ae38d4c6e5bc737b748ed1c249f9894a55b71','bf05dca9ce5629230a61c0e999e1ddbd52b370f9cb20e7d37c9d49cea15f8e70')
    manifest_id='RESUMHEADPP1M2SOURCE';manifest=dict(id=manifest_id,unit='grpo-lab-'+manifest_id.lower()+'.service',actor_argv=runtime.core().actor_argv(manifest_id,18799),resource_request=dict(ports=[18799]),native_M2_root_binding=dict(single_M1_observer_disabled=True,original_K6_indices=[0,1],policy_version='base'))
    ref=dict(path=str(ROOT/'grpo_workstation_lab/experiments'/manifest_id/'manifest.json'),bytes=1024,sha256='a'*64);owner=dict(unit=manifest['unit'],main_pid=3,main_start_ticks=9,invocation_id='b'*32,control_group='/owned')
    caller.guard(manifest,ref,owner,None,None)
    for render,cap in (([],None),(None,{}),([],{})):rejects('fabricated pre-POST rendering/cache',lambda r=render,c=cap:caller.guard(manifest,ref,owner,r,c))
    changed=copy.deepcopy(manifest);changed['actor_argv'][changed['actor_argv'].index('--max-num-seqs')+1]='1';rejects('original single-row argv',lambda:caller.guard(changed,ref,owner,None,None))
    chain=prelaunch(parent)
    newparent=load(H/(P+'parent-v1.py'));a=newparent.authority();prep=json.loads(raw(newparent.PREPARATION));worker=prep['packet']['worker-v1.py']
    m=dict(id=manifest_id,unit=manifest['unit'],command=['/usr/bin/env','--chdir='+str(ROOT),str(ROOT/'benchmarks/.venv/bin/python'),worker['path'],'--worker','--manifest',str(ROOT/'grpo_workstation_lab/experiments'/manifest_id/'manifest.json')],source_sha256={str(Path(worker['path']).relative_to(ROOT)):worker['sha256']},resource_request=dict(timeout_seconds=180,timeout_stop_seconds=90,cpu_threads=2,host_ram_peak_gib_estimate=49,host_ram_reserve_gib=0,physical_gpu_indices=[0],artifact_root=str(ROOT/'grpo_workstation_lab/experiments'/manifest_id)))
    a.owned_startup_command(m,[0,1])
    for key,value in (('timeout_seconds',4500),('timeout_stop_seconds',89),('cpu_threads',8),('host_ram_peak_gib_estimate',64),('physical_gpu_indices',[1])):
        bad=copy.deepcopy(m);bad['resource_request'][key]=value;rejects('owned command '+key,lambda bad=bad:a.owned_startup_command(bad,[0,1]))
    bad=copy.deepcopy(m);bad['command'][3]=str(H/'grpo31-original-M1-request-schema-recovery-resume-20261011-worker-v1.py');rejects('old M1 worker identity',lambda:a.owned_startup_command(bad,[0,1]))
    for name in ('assembly-v1.py','parent-v1.py','worker-v1.py','helper-v1.py','wrapper-v1.py'):
        module=load(H/(P+name));saved=sys.argv;sys.argv=[module.__file__]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as stream:module.main()
            assert 'DEFAULT_OFF' in stream.getvalue()
        finally:sys.argv=saved
    assert not any(n=='torch' or n.startswith('vllm.') for n in sys.modules)
    pins={path:pin for path,pin in PINS.items() if not(path.startswith(str(H/(P))) and (path.endswith('preparation-v1.json') or path.endswith('helper-v1.py')))}
    result=dict(schema='grpo31_original_K6_native_M2_actor_source_proof_v1',passed=True,source_proof_passed=True,gates=dict(original_two_bodies_seeds_unchanged=True,deferred_native_evidence_boundary=True,actual_caller_once_posts_and_rendered_response=True,actual_cache_config_export_once=True,native_one_maxlen_startup_pool_bound_passes=True,sampler_source_inverse=True,two_row_request_seed_slot_mapping=True,original_copy_join_and_raw_q_math_preserved=True,actual_parent_run_lease_launch_owned_command_before_LAB_lock=True,owned_failure_unknown_owner_never_signaled=True,worker_resource_lifetime_full_inverse=True,default_off_entries=True,no_framework_or_GPU=True),negatives=NEG,sampler=s,pair=pair_result,cache=cache_result,startup_pool_bound=startup_result,prelaunch_calls=chain,source_pins=pins,source_metadata_read_bytes=READ[0],wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,reused_M2_function_proof=dict(path=str(H/'grpo31-original-K6-native-M2-prep-resume-20261011-proof-v1.json'),bytes=6410,sha256='37842649ae54b09ac15e1aa84fbfda1b96f1940c7fd779c2792089fda18ad10b'),scope='Actual source functions with RAM metadata/IO collaborators; model/header/library/source preflight leaf held, no native runtime/fit/RNG/graph qualification; final held PREP/helper pins published after this receipt',quality_promotion=False)
    OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({k:result[k] for k in ('passed','source_metadata_read_bytes','wall_seconds','peak_RSS_KiB')}))

if __name__=='__main__':main()
