"""Actual pinned native warmup scheduler source through private registration/drain."""
import ast,builtins,copy,hashlib,json,os,resource,sys,time
from pathlib import Path
from types import ModuleType,SimpleNamespace as NS
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research';A=ROOT/'grpo_workstation_lab/adapters';V=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
P='grpo31-native-M2-warmup-recovery-resume-20261011-';OLD='grpo31-native-M2-import-order-recovery-resume-20261011-'
PINS={};READ=0;GATES=[];NEG=[]

def raw(p):
    global READ
    p=Path(p);assert p==p.resolve() and 0<p.stat().st_size<=2**21
    b=p.read_bytes()
    PINS[str(p)]=dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return b

def load(p):
    m=ModuleType('_source_'+p.stem.replace('-','_'));m.__file__=str(p);exec(compile(raw(p),str(p),'exec'),vars(m));return m

def gate(name,value):assert value,name;GATES.append(name)
def reject(name,fn):
    try:fn()
    except (ValueError,AssertionError):NEG.append(name);return
    raise AssertionError(name)
def function(p,name,ns,cls=None):
    b=raw(p);tree=ast.parse(b);nodes=tree.body
    if cls:nodes=next(n for n in nodes if isinstance(n,ast.ClassDef) and n.name==cls).body
    node=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile('from __future__ import annotations\n'+ast.get_source_segment(b.decode(),node).lstrip(),str(p)+':exact_'+name,'exec'),ns);return ns[name]

def pipeline(runtime,*,capture_fail=False):
    modules={};old_import=builtins.__import__;oldmods=dict(sys.modules);oldenv=dict(os.environ)
    c=runtime.warmup_candidate();_,warmup=c.warmup_source(raw(c.WARMUP));_,resident=runtime.core().resident_source(raw(runtime.core().RESIDENT));_,tap=runtime.sampler_source(raw(runtime.TAP))
    events=[]
    def module(name,source,path):
        m=ModuleType(name);m.__file__=str(path);sys.modules[name]=m;modules[name]=m;exec(compile(source,str(path)+':private_native_M2','exec'),vars(m));return m
    def after(*a,**k):
        if capture_fail:raise ValueError('native resident failed join')
        events.append('resident_after_success');return {}
    leaf=NS(ResidentGuardError=type('ResidentGuardError',(ValueError,),{}),VLLM_ROOT=V,capture_after_request=after,capture_base_resident=lambda *a,**k:None,write_receipt=lambda *a,**k:None)
    leaf.require_base_request=function(A/'vllm30_v2_resident_identity_v3.py','require_base_request',{})
    def importing(name,*args,**kwargs):
        if name in modules:return modules[name]
        if name=='vllm30_v2_resident_identity_v3':return leaf
        if name=='vllm30_capture_tap_v1':return NS(_write=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No actor warmup write')),native_terminal=lambda *a,**k:None)
        if name=='live_sampler_binding_v1':return NS(bind_http_completion=lambda **k:None)
        if name.startswith(('torch','vllm.','numpy','triton','transformers')):raise AssertionError('No framework '+name)
        return old_import(name,*args,**kwargs)
    try:
        builtins.__import__=importing;os.environ['INVOCATION_ID']='a'*32;os.environ['GRPO_LAB_V2_RESIDENT_DIR']='/RAM';os.environ['GRPO_LAB_CAPTURE_DIR']='/RAM'
        w=module('vllm30_v2_natural4_warmup_v1',warmup,c.WARMUP)
        r=module('vllm30_v2_resident_hook_v5',resident,runtime.core().RESIDENT);t=module('vllm30_v2_capture_tap_v2',tap,runtime.TAP)
        r._directory=lambda:Path('/RAM');r._rank=lambda:0;r._boot_id=lambda:'nativeboot';r._failure=lambda *a,**k:events.append('retained_failure')
        source=NS(require=lambda ok,message:None if ok else (_ for _ in ()).throw(ValueError(message)))
        # These exact selected-site wrappers capture the privately compiled helpers.
        head=dict(source=source,ordinary=t,_original_register=t.register,_original_postprocess=t.capture_postprocess)
        for name in ['register','capture_postprocess','observe_native_call']:
            function(A/'native_current_head_capture_v1.py',name,head)
        t.register=head['register'];t.capture_postprocess=head['capture_postprocess']
        finish_wrap=dict(source=source,frozen=r,_before=r.before_request,_after=r.after_request_finished)
        for name in ['before_request','after_request_finished']:
            function(A/'native_current_head_scheduler_finish_v1.py',name,finish_wrap)
        r.before_request=finish_wrap['before_request'];r.after_request_finished=finish_wrap['after_request_finished']
        record=dict(pid=os.getpid(),pp_rank=0,boot_id='nativeboot',invocation_id='a'*32)
        runner=NS(_grpo_resident_identity_v5=record,lora_manager=NS(list_adapters=lambda:[]),is_last_pp_rank=True,sampler=NS(),pooling_runner=None,_remove_request=lambda id:events.append(('native_remove',id)))
        class SamplingParams:
            __module__='vllm.sampling_params'
            def __init__(self,**kw):self.__dict__.update(kw)
            def __eq__(self,other):return type(self)==type(other) and self.__dict__==other.__dict__
        ns={'SamplingParams':SamplingParams};factory=function(V/'sampling_params.py','for_sampler_warmup',ns,'SamplingParams');SamplingParams.for_sampler_warmup=staticmethod(factory)
        class Request:
            def __init__(self,id,ids,params,pool,mm_features):
                self.request_id=id;self.prompt_token_ids=ids;self.sampling_params=params;self.pooling_params=pool;self.mm_features=mm_features;self.num_computed_tokens=0;self.lora_request=None;self.prompt_embeds=None;self.prompt_is_token_ids=True
        class NewRequestData:
            def __init__(self,**kw):self.__dict__.update(kw)
        ns={'strip_covered_mm_data':lambda features,*a,**k:features,'Request':Request};frm=function(V/'v1/core/sched/output.py','from_request',ns,'NewRequestData');NewRequestData.from_request=classmethod(frm)
        class Empty:
            @staticmethod
            def make_empty():return NS(scheduled_new_reqs=[],finished_req_ids=set(),preempted_req_ids=set())
        runner.vllm_config=NS(is_mm_encoder_only=False);runner.num_speculative_steps=0;runner.decode_query_len=1;runner.is_encoder_decoder=False;runner.model_state=NS(max_encoder_len=0);runner.is_pooling_model=False
        runner.scheduler_config=NS(max_num_seqs=2,max_num_batched_tokens=1024);runner.kv_cache_config=NS(kv_cache_groups=[NS(kv_cache_spec=NS())],num_blocks=100);runner.kv_block_zeroer=None;runner.kv_connector=NS(set_disabled=lambda x:events.append(('KV_disabled',x)));runner.model_config=NS(get_vocab_size=lambda:262144)
        scheduled=[];sampled=[]
        staged=A/'vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py';st=ast.parse(raw(staged));cls=next(n for n in st.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
        add=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='add_requests')
        loop=add.body[0];resident_hook=next(n for n in loop.body if isinstance(n,ast.If) and 'before_request' in ast.unparse(n))
        last=next(n for n in loop.body if isinstance(n,ast.If) and 'register(self, new_req_data)' in ast.unparse(n));tap_hook=next(n for n in last.body if isinstance(n,ast.If) and 'register(self, new_req_data)' in ast.unparse(n))
        finish=function(staged,'finish_requests',{},'GPUModelRunner')
        def execute(output):
            if output.finished_req_ids:finish(runner,output);return
            for req in output.scheduled_new_reqs:
                ns=dict(self=runner,new_req_data=req,req_id=req.req_id)
                for node in [resident_hook,tap_hook]:exec(compile(ast.Module(body=[node],type_ignores=[]),str(staged)+':exact_register_hooks','exec'),ns)
            ids=list(output.num_scheduled_tokens);runner._batch_ids=ids;scheduled.append((ids,dict(output.num_scheduled_tokens)))
        def sample(grammar):
            ids=runner._batch_ids;sampled.append(ids)
            marker=object();calls=[]
            result=head['observe_native_call'](lambda *a:calls.append(a) or marker,runner.sampler,None,NS(req_ids=ids))
            assert result is marker and len(calls)==1
            t.capture_postprocess(runner,NS(req_ids=ids),NS(),grammar)
        ns=dict(Request=Request,NewRequestData=NewRequestData,SamplingParams=SamplingParams,SchedulerOutput=Empty,CachedRequestData=Empty,GrammarOutput=lambda **kw:NS(**kw),np=NS(full=lambda *a,**k:NS(),int32='int32'),torch=NS(accelerator=NS(synchronize=lambda:events.append('native_device_sync'))),_warmup_block_counter=lambda runner:lambda tokens,spec:1,logger=NS(warning=lambda *a:None))
        warm=function(V/'v1/worker/gpu/warmup.py','_warmup_kernels',ns)
        warm(runner,execute,sample)
        gate('actual installed native scheduler emits exact M2 warmup batch sequence',sampled==[['_warmup_0_','_warmup_1_']]*3+[['_warmup_0_']])
        gate('actual installed native callbacks drain both after4 batches',runner._grpo_v5_warmup_pending==set() and runner._grpo_v2_warmup_ids==set() and runner._grpo_v5_warmup_closed is True and runner._grpo_v2_warmup_batch_index==4)
        gate('native finish callback precedes each native request retirement',events.index('resident_after_success')<events.index(('native_remove','_warmup_0_')) and events.count('resident_after_success')==2)
        gate('no actor or native M2 sampler metadata issued by warmup',not hasattr(runner,'_grpo_v2_requests') and not hasattr(runner,'_native_M2_sampler_step'))
        gate('selected current-head and scheduler-finish wrappers delegate both warmup IDs',runner._grpo_finish_admitted_ids==set(c.IDS) and not hasattr(runner.sampler,'_grpo_current_head_requests') and not hasattr(runner.sampler,'_grpo_current_head_pending'))
        # Exact native-generated request is used as the classification positive.
        params=SamplingParams.for_sampler_warmup();req=NewRequestData.from_request(Request('_warmup_1_',[0,1],params,None,[]),([],),[0,1])
        gate('actual factory native classifier1 admitted',w.classify_request(req))
        old=ModuleType('_old_warmup');exec(compile(raw(c.WARMUP),str(c.WARMUP),'exec'),vars(old));reject('original classifier rejects native second warmup',lambda:old.classify_request(req))
        for attr,value in [('req_id','_warmup_2_'),('prompt_token_ids',[0,2]),('prefill_token_ids',[0]),('num_computed_tokens',1),('mm_features',[1]),('pooling_params',{}),('lora_request',{})]:
            bad=copy.deepcopy(req);setattr(bad,attr,value);reject('modified warmup '+attr,lambda bad=bad:w.classify_request(bad))
        bad=copy.deepcopy(req);bad.sampling_params.temperature=1;reject('modified warmup native sampler controls',lambda:w.classify_request(bad))
        req.req_id='_warmup_0_';reject('duplicate resident warmup',lambda:r.before_request(runner,req,req.req_id));reject('duplicate tap warmup',lambda:t.register(runner,req))
        reject('external warmup native terminal',lambda:t.native_terminal(NS(request_id='_warmup_1_'),None,None))
        reject('unregistered/retired native warmup finish',lambda:r.after_request_finished(runner,'_warmup_0_'))
        # Fresh descriptors exercise only the guarded warmup branch; no arrays.
        fresh=NS(_grpo_v2_warmup_ids=set(c.IDS),_grpo_v2_warmup_batch_index=0)
        for ids in [['_warmup_1_','_warmup_0_'],['_warmup_1_'],['_warmup_0_','foreign'],['_warmup_0_','_warmup_0_'],['_warmup_2_']]:reject('changed/mixed warmup batch '+str(ids),lambda ids=ids:t.capture_postprocess(fresh,NS(req_ids=ids),NS(),None))
        fresh._grpo_v2_warmup_batch_index=4;reject('fifth warmup batch',lambda:t.capture_postprocess(fresh,NS(req_ids=list(c.IDS)),NS(),None))
        runner._grpo_v5_warmup_pending=set(c.IDS);runner._grpo_v2_warmup_ids=set(c.IDS);runner._grpo_v5_warmup_closed=False
        def failed_after(*a,**kw):raise ValueError('native resident failed join')
        r.capture_after_request=failed_after;reject('failed warmup resident check retains pending',lambda:r.after_request_finished(runner,'_warmup_0_'));gate('failed finish retains both warmup maps',runner._grpo_v5_warmup_pending==set(c.IDS) and runner._grpo_v2_warmup_ids==set(c.IDS) and runner._grpo_v5_warmup_closed is False)
        external=NS(req_id='chatcmpl-root-K6-0-01234567',lora_request=None,prompt_token_ids=[1,2],sampling_params=NS())
        reject('external ACTING cannot precede resident warmup drain',lambda:r.before_request(runner,external,external.req_id));reject('external ACTING cannot precede sampler warmup drain',lambda:t.register(runner,external))
        return dict(native_scheduled=scheduled,sampled=sampled,source_callbacks='Exact installed _warmup_kernels, SamplingParams.for_sampler_warmup and NewRequestData.from_request; exact staged resident/tap hook AST plus whole finish_requests; exact selected current-head register/postprocess/observe_native_call and scheduler finish before/after wrappers',collaborators='Descriptor constructors/native arrays/grammar/KV allocator/device synchronization and resident identity leaf. Actual unchanged source creates IDs/prompts/params/scheduler/decode/finish sequence. No framework/native arrays or model math executed.')
    finally:
        builtins.__import__=old_import;os.environ.clear();os.environ.update(oldenv)
        for name in list(sys.modules):
            if name not in oldmods:sys.modules.pop(name,None)
        sys.modules.update(oldmods)

def proof():
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));started=time.monotonic();sys.path.insert(0,str(A))
    runtime=load(H/(P+'runtime-v1.py'));candidate=runtime.warmup_candidate()
    for name in ['assembly-v1.py','parent-v1.py']:
        gate(name+' exact inherited identity inverse',raw(H/(P+name)).decode().replace(P,OLD)==raw(H/(OLD+name)).decode())
    bootstrap=load(H/(OLD+'proof-v1.py'));bootstrap.P=P
    positive=bootstrap.bootstrap(True,repeat=True);gate('full original site imports bind private warmup before dependent resident/tap',positive['outcome']=='complete')
    gate('preimported classifier rejects before original site imports',bootstrap.bootstrap(True,preimport='vllm30_v2_natural4_warmup_v1')['outcome']=='Native M2 helper must install before native import/capture')
    gate('native activation/source guard still checks original bytes',runtime.helper_provenance()['warmup_original_source_sha256']==candidate.WARMUP_SHA)
    result=pipeline(runtime)
    audit={}
    for name in ['vllm30_v2_activation_v5.py','live_sampler_binding_v2.py','native_current_density_probe_v1.py','native_current_head_capture_v1.py','native_current_head_scheduler_finish_v1.py','single5090_native_resident_v1.py','native_autoregressive_trace_witness_v1.py','vllm30_v2_natural4_patch_v5.py']:
        p=A/name;audit[name]=hashlib.sha256(raw(p)).hexdigest()
    inherited=json.loads(raw(H/(OLD+'proof-v1.json')));gate('retained import-order and unchanged arithmetic controls reused',inherited['passed'] is True)
    out=dict(schema='grpo31_native_M2_exact_warmup_source_proof_v1',passed=True,source_review_passed=True,blockers=[],gates=GATES,negatives=NEG,bootstrap=positive,native_warmup_pipeline=result,source_pins=PINS,dependent_helper_audit=audit,retained_import_order_proof=dict(path=str(H/(OLD+'proof-v1.json')),bytes=len(raw(H/(OLD+'proof-v1.json'))),sha256=hashlib.sha256(raw(H/(OLD+'proof-v1.json'))).hexdigest()),qualification=dict(actual_native_warmup=False,framework_fullgraph=False,numerical=False,actor_gain=False,whole_GRPO_cycle=False),resource=dict(CPU=43,CUDA_VISIBLE_DEVICES='',math_threads=1,source_read_bytes=READ,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_seconds=time.monotonic()-started))
    out['dependent_helper_contracts']={'selected_current_head':'Exact register/postprocess/native-call wrapper source exercised; both native warmup IDs bypass action arrays/current-head writes and delegate private tap.', 'selected_scheduler_finish':'Exact before/after wrapper source exercised; each admitted warmup ID delegates private resident callback before native removal.', 'selected_single5090_resident':'Base install substitutes capture_base_resident/capture_after_request only; before/after override requires updated_policy=True, excluded by unchanged base-policy site.', 'activation_and_binding':'Original activation/check_sources remain exact. Actual original site/import chain binds classifier then resident/tap before live sampler/density imports.', 'unselected_trace_and_postupdate':'Autoregressive trace observer is not installed in selected base current-head route. Postupdate resident callbacks are imported dependencies but are not installed when updated_policy=False.', 'launcher_source_pins':'Historical launcher/activation source hashes still refer to byte-identical original helper files; private compiled hashes are separately exported as provenance.'}
    q=H/(P+'proof-v1.json');assert not q.exists();q.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=len(GATES),negatives=len(NEG),resource=out['resource'])))
def main():
    global READ
    original=Path.read_bytes
    def bounded(path):
        global READ
        path=Path(path);before=path.stat()
        assert path==path.resolve() and path.is_relative_to(ROOT) and path.suffix in ('.py','.json','.md') and 0<before.st_size<=2**21
        value=original(path);after=path.stat()
        assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
        READ+=len(value);assert READ<=64*2**20
        PINS[str(path)]=dict(path=str(path),bytes=len(value),sha256=hashlib.sha256(value).hexdigest())
        return value
    Path.read_bytes=bounded
    try:proof()
    finally:Path.read_bytes=original
if __name__=='__main__':main()
