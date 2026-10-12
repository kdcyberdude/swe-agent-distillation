"""Run whole actual native execute_model/sample_tokens/sample and observer hooks.

All model, CUDA, state-array and kernel leaves are explicit CPU facades. This
proves callback/observer coverage and failure cleanup, not numerical performance.
"""
import ast,builtins,copy,hashlib,importlib.util,json,math,os,struct,sys,time
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType,SimpleNamespace as NS,MethodType

H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='baseline32k-vllm-head-gap-'
A=ROOT/'grpo_workstation_lab/adapters';CHECKS=[]


def check(name,value):
    if not value:raise AssertionError(name)
    CHECKS.append(name)


def load(path):
    spec=importlib.util.spec_from_file_location('_CPU_lifecycle_'+Path(path).stem,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def selected(source,names,ns):
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check('exact_original_functions_'+','.join(names),len(nodes)==len(names))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<exact_source_CPU_facade>','exec'),ns)


class Value:
    def __init__(self,value):self.value=value
    def item(self):return self.value
    def __float__(self):return float(self.value)
    def __int__(self):return int(self.value)
    def __bool__(self):return bool(self.value)
    def __sub__(self,other):return Value(self.value-(other.value if isinstance(other,Value) else other))


class Array:
    """Tiny synthetic CPU descriptor; never a torch/numpy/model tensor."""
    dtype='CPU_FACADE';ndim=1
    def __init__(self,values):self.values=values;self.shape=[len(values)]
    def __len__(self):return len(self.values)
    def __getitem__(self,index):
        if isinstance(index,tuple):return Value(self.values[index[0]][index[1]])
        if isinstance(index,list):return Array([self.values[i] for i in index])
        value=self.values[index]
        return Array(value) if isinstance(value,list) else Value(value)
    def tolist(self):return copy.deepcopy(self.values)
    def numel(self):return len(self.values)
    def detach(self):return self
    def float(self):return self
    def contiguous(self):return self
    def view(self,*args):return self
    def cpu(self):return self
    def numpy(self):return self
    def tobytes(self):return b''.join(struct.pack('<f',v) for v in self.values)


class Tensor(Array):
    ndim=2
    def __init__(self,values):super().__init__(values);self.shape=[len(values),len(values[0]) if values else 0]
    def __getitem__(self,index):
        if isinstance(index,list):return Tensor([self.values[i] for i in index])
        return super().__getitem__(index)


class Clock:
    value=0.
    def __call__(self):self.value+=.00001;return self.value


class Event:
    def __init__(self,enable_timing=True):self.recorded=False
    def record(self,stream):self.recorded=True
    def query(self):return self.recorded
    def elapsed_time(self,other):return .25


def pipeline(runtime,mode):
    part=H/(P+'CPUpartials-v3')/(mode+'-'+str(time.time_ns()));part.mkdir(parents=True,mode=0o700)
    capture=part/'capture';capture.mkdir(mode=0o700)
    (part/'manifest.json').write_text(json.dumps({'CPU_FACADE_ONLY':True,'root_authorized_once':False}))
    before_modules=dict(sys.modules);before_env=dict(os.environ);original_import=builtins.__import__
    cuda=NS(Event=Event,current_stream=lambda:'CPU_fake_joined_native_stream')
    torch=NS(Tensor=Tensor,uint8='CPU_fake_uint8',cuda=cuda,
        inference_mode=lambda:lambda function:function,isfinite=lambda value:math.isfinite(float(value)),
        no_grad=nullcontext,logsumexp=lambda row,dim:Value(math.log(sum(math.exp(v) for v in row.values))))
    native=ModuleType('CPU_FACADE_NATIVE');native.__dict__.update(torch=torch,
        step_eplb_after=lambda:lambda function:function,CUDAGraphMode=NS(FULL='FULL',PIECEWISE='PIECEWISE'),
        SchedulerOutput=type('SchedulerOutput',(),{}),IntermediateTensors=type('IntermediateTensors',(),{}),
        ModelRunnerOutput=type('ModelRunnerOutput',(NS,),{}),InputBatch=type('InputBatch',(),{}),
        GrammarOutput=type('GrammarOutput',(),{}),SamplerOutput=type('SamplerOutput',(),{}),
        ExecuteModelState=NS,BatchDescriptor=NS,pcp=NS(maybe_restore_pcp_for_sampling=lambda manager,hidden,batch:(hidden,batch)),
        maybe_prepare_dcp_local_seq_lens=lambda *args,**kwargs:None,build_slot_mappings_by_layer=lambda *args:None,
        set_forward_context=lambda *args,**kwargs:nullcontext(),requires_raw_input_tokens=lambda model:False)
    native.ModelRunnerOutput.with_kv_conn_output_only=staticmethod(lambda output:NS(kv_connector_output=output))
    native.ModelRunnerOutput.with_ec_conn_output=staticmethod(lambda output,ec:output)
    trace=[];tap=ModuleType('vllm30_v2_capture_tap_v2');head=ModuleType('native_current_head_capture_v1')
    try:
        os.environ.update(INVOCATION_ID='CPU_FACADE_NO_ACTOR_AUTHORITY',GRPO_LAB_CAPTURE_DIR=str(capture))
        source=NS(require=lambda ok,msg:check('original_guard:'+msg,ok),sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest())
        writer={};selected((A/'vllm30_capture_tap_v1.py').read_text(),['_write'],writer)
        writer.update(os=os,Path=Path,hashlib=hashlib,json=json)
        _,tap_text=runtime.sampler_source(runtime.frozen(runtime.TAP,runtime.TAP_SHA))
        tap.__dict__.update(hashlib=hashlib,json=json,math=math,os=os,_write=writer['_write'],
            classify_request=lambda req:False,require_known_warmup_id=lambda req_id,known:False,
            _native_M2_cache_witness=lambda runner:trace.append('existing_cache_identity_leaf'))
        selected(tap_text,['register','capture_postprocess'],tap.__dict__)
        head.__dict__.update(source=source,ordinary=tap,_original_register=tap.register,
            _original_postprocess=tap.capture_postprocess,hashlib=hashlib,os=os,time=time,
            _manifest={'current_head_capture':{'policy_version':'base','policy_checkpoint':'CPU_FACADE_UNAUTHORIZED'}},
            _artifact=part,BASE_SHA='0'*64,BASIS='shared_native_backbone_independent_current_head')
        selected(runtime.frozen(runtime.HEAD,runtime.HEAD_SHA),
            ['raw_bytes','independent_logprob','register','observe_native_call','capture_postprocess'],head.__dict__)
        tap.register=head.register;tap.capture_postprocess=head.capture_postprocess
        sys.modules.update({'vllm.v1.worker.gpu.model_runner':native,
            'vllm30_v2_capture_tap_v2':tap,'native_current_head_capture_v1':head})
        def importing(name,*args,**kwargs):
            if name=='torch':return torch
            if name=='vllm30_v2_capture_tap_v2':return tap
            if name.startswith(('torch.','vllm.','numpy','triton','transformers')):raise AssertionError('No framework imports '+name)
            return original_import(name,*args,**kwargs)
        builtins.__import__=importing
        model=NS()
        def forward(*args,**kwargs):
            trace.append('original_backbone_leaf')
            if mode=='forward_exception':raise ValueError('original forward leaf failure')
            return Tensor([[0.,1.,2.],[0.,1.,2.]])
        def logits(hidden):trace.append('actual_compute_logits_called');return Tensor([[.2,.5,-.3,-1.]]*2)
        model.compute_logits=logits
        class Sampler:
            def __call__(self,logits,batch):
                def original(sampler,logits,batch):
                    trace.append('actual_original_sampler_called')
                    if mode=='sampler_exception':raise ValueError('original sampler leaf failure')
                    count=0 if mode in ('dummy_null','prefill') else 1
                    scores=[row[1]-math.log(sum(math.exp(value) for value in row)) for row in logits.values]
                    return NS(num_sampled=Array([count,count]),num_rejected=Array([0,0]),
                        sampled_token_ids=Tensor([[1],[1]]),logprobs_tensors=NS(logprob_token_ids=Tensor([[1],[1]]),logprobs=Tensor([[scores[0]],[scores[1]]])))
                return head.observe_native_call(original,self,logits,batch)
        sampler=Sampler();sampler.trace_replay_state=None;sampler.logprobs_mode='raw_logprobs'
        sampler.sampling_states=NS(vocab_size=4,temperature=NS(np=[1.,1.]),top_p=NS(np=[1.,1.]),top_k=NS(np=[4,4]),
            min_p=NS(np=[0.,0.]),num_logprobs=[0,0],seeds=NS(np=[2026092900,2026092901]),seeds_set=[True,True])
        sampler.penalties_state=NS(use_penalty=[False,False]);sampler.needs_logits_processing=[False,False]
        ids=['chatcmpl-CPU-K6-0','chatcmpl-CPU-K6-1'] if mode!='dummy_null' else ['_warmup_0_','_warmup_1_']
        lengths=Array([2627,2627]);tokens=Array([[0]*2627,[0]*2627])
        state=NS(req_id_to_index={native:i for i,native in enumerate(ids)},num_computed_tokens_np=[2626,2626],
            num_computed_tokens=NS(gpu=Array([2626,2626])),total_len=NS(gpu=lengths),prompt_len=NS(np=[2626,2626],gpu=Array([2626,2626])),all_token_ids=NS(gpu=tokens))
        sampler.req_states=state
        positions=[0,0] if mode=='prefill' else [2626,2626]
        batch=NS(req_ids=ids,num_tokens=2,num_tokens_after_padding=2,num_reqs=2,num_reqs_after_padding=2,
            max_query_len=1,is_padding=False,input_ids=Array([0,0]),positions=Array(positions),seq_lens=Array([2627,2627]),
            idx_mapping=Array([0,1]),idx_mapping_np=[0,1],logits_indices=[0,1],query_start_loc=Array([0,1,2]),
            num_draft_tokens=0,has_structured_output_reqs=False,has_prefill=mode=='prefill')
        descriptor=NS(num_tokens=0 if mode=='empty_descriptor' else 2,num_reqs=2,max_query_len=1,num_ubatches=1,
            cg_mode='NONE' if mode=='dummy_null' else 'FULL',num_active_loras=0)
        native.dispatch_cg_and_sync_dp=lambda *args,**kwargs:(descriptor,None)
        native.InputBatch.make_dummy=staticmethod(lambda *args,**kwargs:batch)
        capture_calls=[]
        class AsyncOutput:
            def __init__(self,model_runner_output,sampler_output,num_sampled_tokens,**kwargs):
                self.num_sampled_tokens_np=num_sampled_tokens;self.sampled_token_ids=sampler_output.sampled_token_ids
                self.logprobs_tensors=sampler_output.logprobs_tensors
                self.copy_event=NS(synchronize=lambda:capture_calls.append('original_copy_event_synchronize'))
        native.AsyncOutput=AsyncOutput
        def postprocess(mapping,sampled,num_sampled,*args):
            trace.append('actual_postprocess_sampled_called')
            for i,count in enumerate(num_sampled.values):
                if count:tokens.values[i].append(sampled.values[i][0]);lengths.values[i]+=1
        runner=NS(model=model,sampler=sampler,req_states=state,execute_model_state=None,
            lora_manager=NS(list_adapters=lambda:[]),lora_config=None,is_encoder_decoder=False,is_first_pp_rank=True,is_last_pp_rank=True,
            pcp_manager=None,dp_size=1,dp_rank=0,parallel_config=NS(),ubatch_runner=None,decode_query_len=1,
            observability_config=NS(cudagraph_metrics=False),input_buffers=NS(dcp_local_seq_lens=None),
            dcp_size=1,dcp_rank=0,cp_interleave=1,kv_cache_config=NS(),attn_groups=[],uses_inputs_embeds=False,
            use_aux_hidden_state_outputs=False,routed_experts_capturer=None,model_config=NS(),vllm_config=NS(
                parallel_config=NS(enable_dbo=False,use_ubatching=False),scheduler_config=NS(async_scheduling=False)),
            eplb=NS(prepare_forward=lambda *args:None),step_timing=NS(record_batch=lambda *args:None,forward_start=lambda:None),
            kv_connector=NS(pre_forward=lambda *args,**kwargs:None,finish_forward=lambda:None,
                post_forward=lambda *args:None,no_forward=lambda *args:'EMPTY'),
            model_state=NS(preprocess_state=lambda *args:None,prepare_attn=lambda *args,**kwargs:None,prepare_inputs=lambda *args:{}),
            cudagraph_manager=NS(run_fullgraph=forward),block_tables=NS(apply_staged_writes=lambda:None),
            speculator=None,num_speculative_steps=0,adaptive_verification=None,batch_sharder=None,rejection_sampler=None,
            pp_handler=None,prompt_logprobs_worker=NS(compute_prompt_logprobs=lambda *args:None),main_stream='main',
            output_copy_stream='copy',check_ep_fault=False,_grpo_v5_warmup_closed=True,_grpo_v2_warmup_ids=set(),
            postprocess_sampled=postprocess,prepare_inputs=lambda *args:batch,prepare_attn=lambda *args:((),()),
            prepare_dummy_attn=lambda *args:((),()),gather_batch_req_state=lambda *args:(None if mode=='dummy_null' else NS(req_ids=ids,num_tokens=2,has_prefill=mode=='prefill'),1),
            _merge_ec_connector_no_forward=lambda *args:'EMPTY')
        for name in ('update_pp_decode_requests','finish_requests','free_states','add_requests','update_requests'):
            setattr(runner,name,lambda *args:None)
        native.__dict__['model_facade']=model
        model=type('CallableModel',(NS,),{'__call__':lambda self,**kwargs:forward(**kwargs)})(compute_logits=logits)
        runner.model=model
        staged=ast.parse(runtime.frozen(runtime.STAGED,runtime.STAGED_SHA));cls=next(n for n in staged.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
        methods=[copy.deepcopy(n) for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('execute_model','sample','sample_tokens')]
        # Future annotations preserve actual decorators without requiring fake type inventories.
        module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*methods],type_ignores=[])
        exec(compile(ast.fix_missing_locations(module),str(runtime.STAGED)+':whole_original_methods','exec'),native.__dict__)
        for name in ('execute_model','sample','sample_tokens'):setattr(runner,name,MethodType(native.__dict__[name],runner))
        runtime.attach_profile(runner);observer=runner._grpo31_decode_profile;observer.clock=Clock()
        if mode!='dummy_null':
            for i,native_id in enumerate(ids):
                params=NS(n=1,logprobs=0,temperature=1.,top_p=1.,top_k=0,min_p=0.,presence_penalty=0.,frequency_penalty=0.,repetition_penalty=1.,seed=2026092900+i)
                tap.register(runner,NS(req_id=native_id,sampling_params=params,prompt_token_ids=[0]*2626))
                witness=runner._grpo_v2_requests[native_id]
                observer.register(native_id,seed=params.seed,prompt_ids_sha256=witness['prompt_sha256'],prompt_tokens=2626,requested_output=2048,policy_epoch='base')
        scheduler=NS(num_scheduled_tokens=dict.fromkeys(ids,1),total_num_scheduled_tokens=0 if mode=='empty_scheduler' else 2,
            scheduled_encoder_inputs={},finished_req_ids=set())
        if mode=='early_sample_return':
            value=runner.sample_tokens(None)
            check('whole_actual_early_sample_return_no_stale_active',value is None and observer.active is None and not observer.rows)
        else:
            failed=None
            try:
                value=runner.execute_model(scheduler,dummy_run=mode=='dummy_null',skip_attn_for_dummy_run=mode=='dummy_null')
                check('execute_model_returns_before_sampling_'+mode,'actual_compute_logits_called' not in trace)
                if mode=='decode':check('actual_execute_return_keeps_ticket',value is None and observer.active is not None and observer.event_objects==2)
                if mode not in ('empty_scheduler','empty_descriptor'):value=runner.sample_tokens(None)
            except ValueError as exc:failed=str(exc)
            if mode.endswith('_exception'):check('actual_original_exception_preserved_'+mode,failed is not None and observer.active is None)
            else:check('actual_pipeline_closed_without_stale_active_'+mode,failed is None and observer.active is None)
        if mode=='decode':
            row=observer.rows[0];labels={item['label'] for item in row['cpu_intervals']}
            check('actual_sample_tokens_called_sample_and_head_and_sampler',trace.count('actual_compute_logits_called')==1 and trace.count('actual_original_sampler_called')==1)
            check('actual_head_and_sampler_events_captured_from_real_callbacks',observer.event_objects==6 and set(row['cuda_stages'])=={'vocabulary_head','actual_native_sampler'})
            check('actual_nested_current_q_and_durable_wall_hooks_captured',{'raw_logits_existing_D2H','independent_FP32_current_density','raw_logits_CPU_sha256',
                'immutable_actor_manifest_file_sha256','ordinary_actual_q_postprocess','durable_token_write:worker',
                'durable_token_write:current-head-raw','durable_token_write:current-head-worker'}<=labels)
            check('actual_original_D2H_join_and6durable_writes_preserved',capture_calls==['original_copy_event_synchronize'] and len(list(capture.glob('*-*.json')))==6)
            result=observer.retire();check('actual_event_completion_and_retirement',all(value==.25 for value in result['rows'][0]['cuda_stages'].values()))
        elif mode in ('dummy_null','prefill','empty_scheduler','empty_descriptor','early_sample_return'):
            check('actual_non_decode_scope_emits_no_events_or_rows_'+mode,observer.event_objects==0 and not observer.rows and not observer.stage_events)
        return dict(mode=mode,trace=trace,event_objects=observer.event_objects,rows=len(observer.rows),active_closed=observer.active is None,
            actual_CPU_witness_files=len(list(capture.glob('*-*.json'))),numerical_or_GPU_or_performance_qualified=False)
    finally:
        builtins.__import__=original_import;os.environ.clear();os.environ.update(before_env)
        for name in list(sys.modules):
            if name not in before_modules:sys.modules.pop(name,None)
        sys.modules.update(before_modules)


def run():
    runtime=load(H/(P+'runtime-v3.py'));results=[]
    for mode in ('decode','dummy_null','prefill','empty_scheduler','empty_descriptor','early_sample_return','forward_exception','sampler_exception'):
        results.append(pipeline(runtime,mode))
    check('no_framework_or_model_imports',not any(name=='torch' or name.startswith('vllm.') for name in sys.modules))
    return dict(schema='baseline32k_actual_native_two_method_CPUlifecycle_proof_v3',status='PASS',checks=CHECKS,results=results,
        whole_actual_source_methods=['execute_model','sample_tokens','sample'],
        whole_actual_nested_hook_functions=['private_M2_register','current_head_register','observe_native_call','raw_bytes','independent_logprob',
            'private_M2_capture_postprocess','current_head_capture_postprocess','original_durable_write'],
        facades=['CPU descriptor arrays with4 synthetic vocabulary values','model forward/head/kernel leaves','fake CUDA events',
            'dispatch/input/attention/copy-state constructors','cache identity leaf','external warmup classification leaves'],
        source_contract='Actual complete native method bodies/decorators and actual original current/q/raw/durable hook bodies execute; numerical/kernel leaves are explicitly synthetic CPU facades.',
        numerical_qualified=False,performance_qualified=False,actor_authority_issued=False,GPU_execution=False,
        framework_imports=False,model_or_DSO_payload_reads=False)


if __name__=='__main__':
    value=run()
    with (H/(P+'CPUlifecycleproof-v3.json')).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=value['status'],checks=len(value['checks']))))
