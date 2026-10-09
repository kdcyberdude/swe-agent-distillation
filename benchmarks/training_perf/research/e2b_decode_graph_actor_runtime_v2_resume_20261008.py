"""Passive actor graph/RNG evidence; imported only by the admitted vLLM worker."""
import ast
import hashlib
import inspect
import os
from pathlib import Path
import textwrap
import time

from e2b_batched_sampler_observer_resume_20261008 import ObserverScreenWitness
import e2b_cycle_runtime_witness_v1 as head
from e2b_public_episode_v1 import require

HERE=Path(__file__).resolve().parent
ARM=os.environ.get('E2B_DECODE_GRAPH_ARM')
GRAPH_CONFIG={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1],
    'cudagraph_specialize_lora':True,'cudagraph_num_of_warmups':1}
STARTUP=[]
STARTUP_ORIGINALS={}


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_head(fields,arm):
    require(arm in ('eager','graph'),'Explicit actor execution arm required')
    # Preserve every original actual-head check; only the declared eager
    # predicate changes. This does not replace the observed field with True.
    code=inspect.getsource(head.check_realized)
    before="and fields['classic_runner'] and fields['enforce_eager']"
    after="and fields['classic_runner'] and fields['enforce_eager'] is (arm == 'eager')"
    require(code.count(before)==1,'Unique original head/eager predicate required')
    code=code.replace(before,after).replace('def check_realized(fields):','def check_realized(fields,arm):',1)
    namespace=dict(vars(head));exec(compile(code,__file__+':declared-eager-head-branch','exec'),namespace)
    return namespace['check_realized'](fields,arm)


def descriptor(value):
    if value is None:return None
    return {k:getattr(value,k) for k in ('num_tokens','num_reqs','uniform','has_lora','num_active_loras')}


def rng_states(metadata):
    require(set(metadata.generators)=={0},'Actual one-row seeded generator required')
    records=[]
    for row,generator in sorted(metadata.generators.items()):
        state=generator.get_state()
        require(str(state.device)=='cpu' and str(state.dtype)=='torch.uint8','Generator state must be represented CPU bytes')
        records.append({'row':row,'initial_seed':generator.initial_seed(),'state_bytes':state.numel(),
            'state_sha256':hashlib.sha256(memoryview(state.numpy())).hexdigest()})
    require(records[0]['initial_seed']==731731,'Original request RNG seed changed')
    return records


def observe_startup(runner_class):
    for name in ('profile_cudagraph_memory','capture_model'):
        original=getattr(runner_class,name)
        STARTUP_ORIGINALS[name]=original
        def wrapped(runner,*args,_name=name,_original=original,**kwargs):
            began=time.monotonic();value=_original(runner,*args,**kwargs)
            require(type(value) is int and value>=0,'Original graph memory return contract differs')
            STARTUP.append({'method':_name,'runner_id':id(runner),'returned_bytes':value,
                'wall_seconds':time.monotonic()-began,'original_called_once':True})
            return value
        setattr(runner_class,name,wrapped)


class GraphActorWitness(ObserverScreenWitness):
    def e2b_decode_graph_head(self):
        require(ARM in ('eager','graph'),'Actor arm environment missing')
        method=head.CycleWitness.e2b_cycle_runtime_witness_v1
        code=inspect.getsource(method)
        tree=ast.parse(textwrap.dedent(code));function=tree.body[0]
        calls=[n for n in ast.walk(function) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='check_realized']
        require(len(calls)==1,'Original head RPC validation seam differs')
        calls[0].func.id='_check';namespace={**vars(head),'_check':lambda fields:check_head(fields,ARM)}
        exec(compile(ast.fix_missing_locations(tree),__file__+':same-native-head-RPC','exec'),namespace)
        fields=namespace[function.name](self)
        runner=self.model_runner;config=self.vllm_config.compilation_config
        mode=getattr(config.cudagraph_mode,'name',str(config.cudagraph_mode))
        fields['decode_graph']={'arm':ARM,'observer_source_sha256':digest(__file__),
            'compilation_mode':int(config.mode),'cudagraph_mode':mode,
            'capture_sizes':config.cudagraph_capture_sizes,'max_capture_size':config.max_cudagraph_capture_size,
            'specialize_lora':config.cudagraph_specialize_lora,'warmups':config.cudagraph_num_of_warmups,
            'max_loras':self.vllm_config.lora_config.max_loras,
            'specialize_active_lora':self.vllm_config.lora_config.specialize_active_lora,
            'breakable':os.environ.get('VLLM_USE_BREAKABLE_CUDAGRAPH'),
            'estimate_applied':os.environ.get('VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'),
            'memory_estimate_bytes':getattr(self,'cudagraph_memory_estimate',0),
            'startup_observations':[r for r in STARTUP if r['runner_id']==id(runner)],
            'KV_num_blocks':runner.kv_cache_config.num_blocks,
            'KV_group_block_sizes':[g.kv_cache_spec.block_size for g in runner.kv_cache_config.kv_cache_groups]}
        for name,original in STARTUP_ORIGINALS.items():setattr(type(runner),name,original)
        fields['decode_graph']['startup_observer_restored']=all(getattr(type(runner),name) is original for name,original in STARTUP_ORIGINALS.items())
        require(fields['decode_graph']['breakable']=='0' and fields['decode_graph']['estimate_applied']=='1',
            'Fixed graph environment differs')
        if ARM=='graph':
            require(fields['decode_graph']['compilation_mode']==0 and mode=='FULL_DECODE_ONLY'
                and config.cudagraph_capture_sizes==[1] and config.max_cudagraph_capture_size==1
                and config.cudagraph_specialize_lora is True and config.cudagraph_num_of_warmups==1
                and self.vllm_config.lora_config.max_loras==1 and not self.vllm_config.lora_config.specialize_active_lora,
                'Minimum decode graph1/LoRA configuration differs')
        else:require(mode=='NONE','Eager control unexpectedly configured graphs')
        return fields

    def e2b_begin_distribution_witness(self,*args):
        require(len(args)==6 and args[-1]=='original','Same original four-row observer required')
        runner=self.model_runner;native_sampler=runner.sampler.forward
        result=super().e2b_begin_distribution_witness(*args)
        import torch
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        from vllm.forward_context import get_forward_context,is_forward_context_available
        state={'forwards':[],'wrappers':[],'RNG':[],'replays':0,'current':None,'pending':None,
            'native_sampler':native_sampler,'original_model_forward':runner._model_forward,
            'original_wrapper_call':CUDAGraphWrapper.__call__,'original_replay':torch.cuda.CUDAGraph.replay}
        def replay(graph,*a,**kw):
            pending=state['pending'];require(pending is not None and graph is pending['graph'],'Replay outside bound model body')
            output=state['original_replay'](graph,*a,**kw);pending['actual_replay_calls']+=1;state['replays']+=1
            return output
        def wrapper_call(wrapper,*a,**kw):
            require(is_forward_context_available() and state['current'] is not None,'Wrapper outside armed model context')
            context=get_forward_context();mode=context.cudagraph_runtime_mode
            entry=wrapper.concrete_cudagraph_entries.get(context.batch_descriptor)
            record={'model_call_index':state['current'],'runtime_mode':getattr(mode,'name',str(mode)),
                'wrapper_mode':getattr(wrapper.runtime_mode,'name',str(wrapper.runtime_mode)),
                'descriptor':descriptor(context.batch_descriptor),'entry_graph_existed':entry is not None and entry.cudagraph is not None,
                'actual_replay_calls':0,'input_tensor_addresses':{k:v.data_ptr() for k,v in kw.items() if isinstance(v,torch.Tensor)}}
            state['pending']={**record,'graph':entry.cudagraph if entry else None}
            try:output=state['original_wrapper_call'](wrapper,*a,**kw)
            finally:
                record['actual_replay_calls']=state['pending']['actual_replay_calls'];state['pending']=None
                state['wrappers'].append(record)
            return output
        def model_forward(*a,**kw):
            context=get_forward_context();batch=runner.input_batch;rows=list(batch.req_ids)
            require(len(rows)==batch.num_reqs==1 and len(batch.lora_id_to_lora_request)==1,'Actual single LoRA request required')
            lora=int(batch.request_lora_mapping[0]);require(lora==1 and set(batch.lora_id_to_lora_request)=={1},'Actual active LoRA1 mapping differs')
            record={'model_call_index':len(state['forwards']),'request_id':rows[0],'num_reqs':batch.num_reqs,
                'lora_id':lora,'active_lora_ids':sorted(batch.lora_id_to_lora_request),
                'computed_tokens':int(batch.num_computed_tokens_cpu[0]),
                'prompt_tokens':len(runner.requests[rows[0]].prompt_token_ids),
                'runtime_mode':getattr(context.cudagraph_runtime_mode,'name',str(context.cudagraph_runtime_mode)),
                'descriptor':descriptor(context.batch_descriptor)}
            state['current']=record['model_call_index']
            try:return state['original_model_forward'](*a,**kw)
            finally:state['current']=None;state['forwards'].append(record)
        observed_sampler=runner.sampler.forward
        def sampler_forward(*a,**kw):
            metadata=inspect.signature(observed_sampler).bind(*a,**kw).arguments['sampling_metadata']
            before=rng_states(metadata);output=observed_sampler(*a,**kw);after=rng_states(metadata)
            state['RNG'].append({'sampler_call_index':len(state['RNG']),'before':before,'after':after,
                'model_call_index':len(state['forwards'])-1,'native_sampler_called_once':True})
            return output
        runner._model_forward=model_forward;CUDAGraphWrapper.__call__=wrapper_call;torch.cuda.CUDAGraph.replay=replay
        runner.sampler.forward=sampler_forward;self._decode_graph_state=state
        return {**result,'graph_arm':ARM}

    def e2b_take_distribution_witness(self,request_id):
        import torch
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        require(hasattr(self,'_decode_graph_state'),'Graph observation not armed')
        state=self._decode_graph_state
        try:
            result=super().e2b_take_distribution_witness(request_id)
        finally:
            self.model_runner._model_forward=state['original_model_forward']
            CUDAGraphWrapper.__call__=state['original_wrapper_call'];torch.cuda.CUDAGraph.replay=state['original_replay']
            del self._decode_graph_state
        result['decode_graph_observation']={'arm':ARM,'source_sha256':digest(__file__),'forwards':state['forwards'],
            'wrappers':state['wrappers'],'RNG':state['RNG'],'actual_replay_calls':state['replays'],
            'model_forward_restored':self.model_runner._model_forward==state['original_model_forward'],
            'wrapper_call_restored':CUDAGraphWrapper.__call__ is state['original_wrapper_call'],
            'replay_restored':torch.cuda.CUDAGraph.replay is state['original_replay'],
            'native_sampler_restored':self.model_runner.sampler.forward==state['native_sampler'],
            'observer_changes_rng_or_model_arithmetic':False,'observed_tensor_clones':0,
            'scope':'Actual pinned wrapper plus native replay invocation, CPU descriptor/active-LoRA mapping and seeded RNG byte snapshots; no model outputs altered.'}
        return result


# Worker extension is imported by WorkerWrapperBase before worker construction.
# Only original startup-return scalars are retained; no capture is performed here.
require(ARM in ('eager','graph'),'Root actor arm environment required before extension import')
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
observe_startup(GPUModelRunner)
