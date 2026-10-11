"""Passive native M2 graph metadata; no tensor/RNG byte observation in timing."""
import ast
import hashlib
import os
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PASSIVE = HERE/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-provider-v1.py'
PASSIVE_SHA = 'b6aa15d509a59bf9669b3d7a5b7cde1761c107077d5cda2d5932ee363a8fde57'
STARTUP = HERE/'e2b_decode_graph_actor_runtime_v2_resume_20261008.py'
GRAPH = HERE.parents[2]/'benchmarks/.venv/lib/python3.12/site-packages/vllm/compilation/cuda_graph.py'
HEAD = HERE/'e2b_cycle_runtime_witness_v1.py'
GRAPH_CONFIG = {'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1,2],
    'cudagraph_specialize_lora':True,'cudagraph_num_of_warmups':1}


def require(ok, message):
    if not ok:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def change(raw, pairs):
    code = raw
    for before, after in pairs:
        require(code.count(before)==1, 'One frozen graph-only source seam required')
        code = code.replace(before,after)
    inverse = code
    for before, after in reversed(pairs):inverse=inverse.replace(after,before)
    require(inverse==raw, 'Whole graph source inverse required')
    return code


def passive_source():
    require(sha(PASSIVE)==PASSIVE_SHA, 'Exact passive original request/seed/commit provider')
    return change(PASSIVE.read_text(), (("and self.vllm_config.model_config.enforce_eager", "and not self.vllm_config.model_config.enforce_eager"),))


def startup_source(expected):
    require(sha(STARTUP)==expected, 'Exact source-bound native graph startup witness')
    return change(STARTUP.read_text(), (("'cudagraph_capture_sizes':[1]", "'cudagraph_capture_sizes':[1,2]"),
        ('config.cudagraph_capture_sizes==[1] and config.max_cudagraph_capture_size==1',
         'config.cudagraph_capture_sizes==[1,2] and config.max_cudagraph_capture_size==2')))


def descriptor(value):
    require(value is not None, 'Bound native graph batch descriptor required')
    return {key:getattr(value,key) for key in ('num_tokens','num_reqs','uniform','has_lora','num_active_loras')}


def attach(runner, wrapper_class, graph_class, get_context, context_available):
    """Native call/replay wrappers; collaborators are native APIs only at actual admission."""
    state = dict(forwards=[],wrappers=[],replays=0,current=None,pending=None,
        original_model=runner._model_forward, original_wrapper=wrapper_class.__call__, original_replay=graph_class.replay)
    def replay(graph,*args,**kwargs):
        pending=state['pending']
        require(pending is not None and graph is pending['graph'], 'Exact current cached model graph replay')
        result=state['original_replay'](graph,*args,**kwargs)
        pending['actual_replay_calls']+=1;state['replays']+=1
        return result
    def wrapper_call(wrapper,*args,**kwargs):
        require(context_available() and state['current'] is not None and state['pending'] is None,
            'One FULL native model wrapper in current forward')
        context=get_context();entry=wrapper.concrete_cudagraph_entries.get(context.batch_descriptor)
        row=dict(model_call_index=state['current'],runtime_mode=context.cudagraph_runtime_mode.name,
            wrapper_mode=wrapper.runtime_mode.name,descriptor=descriptor(context.batch_descriptor),
            entry_graph_existed=entry is not None and entry.cudagraph is not None,actual_replay_calls=0)
        state['pending']={**row,'graph':entry.cudagraph if entry is not None else None}
        try:return state['original_wrapper'](wrapper,*args,**kwargs)
        finally:
            row['actual_replay_calls']=state['pending']['actual_replay_calls']
            state['pending']=None;state['wrappers'].append(row)
    def model_forward(*args,**kwargs):
        require(state['current'] is None and len(state['forwards'])<1088, 'Bounded non-reentrant model calls')
        context=get_context();batch=runner.input_batch;rows=list(batch.req_ids)
        require(len(rows)==batch.num_reqs and 1<=len(rows)<=2 and len(set(rows))==len(rows), 'Exact actual one/two native rows')
        row=dict(model_call_index=len(state['forwards']),request_ids=rows,num_reqs=batch.num_reqs,
            computed_tokens=[int(batch.num_computed_tokens_cpu[i]) for i in range(len(rows))],
            prompt_tokens=[len(runner.requests[req].prompt_token_ids) for req in rows],
            runtime_mode=context.cudagraph_runtime_mode.name,descriptor=descriptor(context.batch_descriptor))
        state['current']=row['model_call_index']
        try:return state['original_model'](*args,**kwargs)
        finally:
            state['current']=None;state['forwards'].append(row)
    runner._model_forward=model_forward;wrapper_class.__call__=wrapper_call;graph_class.replay=replay
    def restore():
        require(state['current'] is None and state['pending'] is None, 'Restore only after native quiescence')
        runner._model_forward=state['original_model'];wrapper_class.__call__=state['original_wrapper'];graph_class.replay=state['original_replay']
        return dict(model_forward_restored=runner._model_forward is state['original_model'],
            wrapper_call_restored=wrapper_class.__call__ is state['original_wrapper'],
            replay_restored=graph_class.replay is state['original_replay'])
    return state, restore


def graph_gate(witness):
    graph=witness['native_graph_observation'];rows=graph['forwards'];wrappers=graph['wrappers']
    require(rows and len(rows)<=1088 and all(graph[key] is True for key in
        ('model_forward_restored','wrapper_call_restored','replay_restored')),
        'Native graph callbacks restored after original pair')
    require([row['model_call_index'] for row in rows]==list(range(len(rows))) and
        len(wrappers)==len(rows) and graph['actual_replay_calls']==sum(row['actual_replay_calls'] for row in wrappers),
        'Exactly bound native model/wrapper calls and replay total')
    admitted={row['internal_request_id'] for row in witness['requests']}
    actual_m2=False
    for model,wrapper in zip(rows,sorted(wrappers,key=lambda row:row['model_call_index'])):
        require(wrapper['model_call_index']==model['model_call_index'] and wrapper['descriptor']==model['descriptor'] and
                wrapper['runtime_mode']==model['runtime_mode'] and wrapper['wrapper_mode']=='FULL' and
                set(model['request_ids'])<=admitted and model['num_reqs']==len(model['request_ids']),
                'Each model graph joins exact native indexed requests/context')
        if model['runtime_mode']=='FULL':
            require(wrapper['entry_graph_existed'] is True and wrapper['actual_replay_calls']==1,
                'Actual existing native graph replay required, not configured mode alone')
            require(all(c>=p for c,p in zip(model['computed_tokens'],model['prompt_tokens'])) and
                    model['descriptor']['num_tokens'] in (1,2) and
                    model['descriptor']['num_tokens']>=model['num_reqs'] and
                    model['descriptor']['uniform'] is True and model['descriptor']['has_lora'] is True,
                    'Only source-bound current LoRA decode graph sizes1/2')
            actual_m2 |= model['num_reqs']==2
        else:
            require(model['runtime_mode']=='NONE' and wrapper['actual_replay_calls']==0, 'Native nondecode fallback remains eager')
    require(graph['actual_replay_calls']>0, 'At least one actual native graph replay required')
    require(graph['actual_two_row_graph_replay'] is actual_m2, 'Actual graph M2 witness exact')
    return actual_m2


def runtime_extension():
    require(os.environ.get('E2B_NATIVE_M2_ADMITTED')=='1' and os.environ.get('E2B_DECODE_GRAPH_ARM')=='graph',
            'Default-off root-owned native graph cohort')
    # Startup is the original native capture/memory observation, with only sizes1/2.
    prep=__import__('json').loads((HERE/'e2b-grpo-native-M2-graph-prep-resume-20261011-preparation-v1.json').read_text())
    require(all(sha(path)==prep['source_sha256'][str(path)] for path in (PASSIVE,STARTUP,GRAPH,HEAD)), 'Exact native graph/source providers')
    startup=ModuleType('_private_original_graph2_startup');startup.__file__=str(STARTUP)
    exec(compile(startup_source(prep['source_sha256'][str(STARTUP)]),str(STARTUP)+':graph_sizes1_2_only','exec'),vars(startup))
    passive=ModuleType('_private_passive_graph_M2');passive.__file__=__file__
    exec(compile(passive_source(),str(PASSIVE)+':declared_native_graph_only','exec'),vars(passive))
    Base=passive.build_extension(startup.GraphActorWitness)
    class GraphNativeM2Witness(Base):
        def e2b_cycle_runtime_witness_v1(self):
            fields=startup.GraphActorWitness.e2b_decode_graph_head(self)
            fields['decode_graph'].update(startup_original_source_sha256=sha(STARTUP),
                startup_generated_source_sha256=hashlib.sha256(startup_source(prep['source_sha256'][str(STARTUP)]).encode()).hexdigest(),
                passive_provider_original_source_sha256=PASSIVE_SHA,
                passive_provider_generated_source_sha256=hashlib.sha256(passive_source().encode()).hexdigest(),
                graph_provider_sha256=sha(__file__))
            return fields
        def e2b_native_m2_head(self):
            return super().e2b_native_m2_head()
        def e2b_begin_m2_distribution_witness(self,requests):
            result=super().e2b_begin_m2_distribution_witness(requests)
            import torch
            from vllm.compilation.cuda_graph import CUDAGraphWrapper
            from vllm.forward_context import get_forward_context,is_forward_context_available
            try:self._native_graph_m2=attach(self.model_runner,CUDAGraphWrapper,torch.cuda.CUDAGraph,get_forward_context,is_forward_context_available)
            except BaseException:
                super().e2b_take_m2_distribution_witness([row['external_request_id'] for row in requests]);raise
            return result
        def e2b_take_m2_distribution_witness(self,request_ids):
            require(hasattr(self,'_native_graph_m2'), 'Native graph observation armed')
            state,restore=self._native_graph_m2
            try:result=super().e2b_take_m2_distribution_witness(request_ids)
            finally:
                restored=restore();del self._native_graph_m2
            actual_m2=any(row['runtime_mode']=='FULL' and row['num_reqs']==2 for row in state['forwards'])
            result['native_graph_observation']=dict(forwards=state['forwards'],wrappers=state['wrappers'],
                actual_replay_calls=state['replays'],actual_two_row_graph_replay=actual_m2,**restored,
                extra_tensor_D2H_bytes=0,extra_RNG_byte_reads=0,observer_changes_sampler_or_model_arithmetic=False)
            graph_gate(result)
            return result
    return GraphNativeM2Witness


if __name__=='__main__':
    print('DEFAULT_OFF_NATIVE_GRAPH_M2')
