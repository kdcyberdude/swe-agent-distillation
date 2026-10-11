"""Tiny actual native-wrapper source controls; no framework/actor import."""
import ast
from dataclasses import dataclass
from enum import Enum
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace
from typing import Any
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-prep-resume-20261011-'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

def rejects(call):
    try:call()
    except ValueError:return
    raise AssertionError('Invalid graph witness admitted')


def native_controls(provider):
    Mode=Enum('Mode','NONE FULL')
    @dataclass(frozen=True)
    class Batch:
        num_tokens:int=2
        num_reqs:int=2
        uniform:bool=True
        has_lora:bool=True
        num_active_loras:int=2
    batch=Batch();context=SimpleNamespace(batch_descriptor=batch,cudagraph_runtime_mode=Mode.FULL)
    marker=object();calls=[]
    class Graph:
        def replay(self):calls.append('native_replay')
    class Wrapper:
        pass
    original_graph=Graph.replay
    raw=provider.GRAPH.read_bytes();text=raw.decode()
    cls=next(node for node in ast.parse(text).body if isinstance(node,ast.ClassDef) and node.name=='CUDAGraphWrapper')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='__call__')
    ns=dict(Any=Any,is_forward_context_available=lambda:True,get_forward_context=lambda:context,
        CUDAGraphMode=Mode,get_offloader=lambda:SimpleNamespace(sync_prev_onload=lambda:calls.append('native_offloader_sync')))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(provider.GRAPH)+':unchanged_actual_call_body','exec'),ns)
    Wrapper.__call__=ns['__call__'];original_wrapper=Wrapper.__call__
    graph=Graph();wrapper=Wrapper();wrapper.runtime_mode=Mode.FULL;wrapper.is_debugging_mode=False
    wrapper.concrete_cudagraph_entries={batch:SimpleNamespace(cudagraph=graph,output=marker)}
    wrapper.runnable=lambda *a,**kw:(calls.append('native_eager_fallback') or marker)
    runner=SimpleNamespace(input_batch=SimpleNamespace(req_ids=['RAM0','RAM1'],num_reqs=2,num_computed_tokens_cpu=[1302,1302]),
        requests={name:SimpleNamespace(prompt_token_ids=[0]*1302) for name in ('RAM0','RAM1')})
    runner._model_forward=lambda *a,**kw:wrapper(*a,**kw)
    original_model=runner._model_forward
    state,restore=provider.attach(runner,Wrapper,Graph,lambda:context,lambda:True)
    assert runner._model_forward() is marker
    assert calls==['native_offloader_sync','native_replay'] and state['replays']==1
    restored=restore();assert all(restored.values())
    assert runner._model_forward is original_model and Wrapper.__call__ is original_wrapper and Graph.replay is original_graph
    witness=dict(requests=[{'internal_request_id':'RAM0'},{'internal_request_id':'RAM1'}],
        native_graph_observation=dict(forwards=state['forwards'],wrappers=state['wrappers'],actual_replay_calls=1,
            actual_two_row_graph_replay=True,**restored))
    assert provider.graph_gate(witness) is True
    negatives=0
    import copy
    for mutate in (
        lambda g:g.update(actual_replay_calls=0),
        lambda g:g.update(replay_restored=False),
        lambda g:g.update(actual_two_row_graph_replay=False),
        lambda g:g['wrappers'][0].update(actual_replay_calls=0),
        lambda g:g['wrappers'][0].update(entry_graph_existed=False),
        lambda g:g['forwards'][0].update(request_ids=['FOREIGN','RAM1']),
        lambda g:g['forwards'][0].update(computed_tokens=[1200,1302]),
        lambda g:g['forwards'][0].update(runtime_mode='NONE'),
    ):
        bad=copy.deepcopy(witness);mutate(bad['native_graph_observation']);rejects(lambda:provider.graph_gate(bad));negatives+=1
    # Native NONE branch calls original runnable; no replay is invented.
    context.cudagraph_runtime_mode=Mode.NONE;calls.clear()
    state,restore=provider.attach(runner,Wrapper,Graph,lambda:context,lambda:True)
    assert runner._model_forward() is marker and calls==['native_eager_fallback'] and state['replays']==0
    restored=restore()
    bad=dict(requests=witness['requests'],native_graph_observation=dict(forwards=state['forwards'],wrappers=state['wrappers'],
        actual_replay_calls=0,actual_two_row_graph_replay=False,**restored))
    rejects(lambda:provider.graph_gate(bad));negatives+=1
    # Native replay exception does not turn into a successful replay and leaves callback restoration possible.
    def failed(graph):raise ValueError('RAM native replay failure')
    Graph.replay=failed;context.cudagraph_runtime_mode=Mode.FULL
    state,restore=provider.attach(runner,Wrapper,Graph,lambda:context,lambda:True)
    rejects(lambda:runner._model_forward());assert state['replays']==0 and all(restore().values())
    assert Graph.replay is failed;Graph.replay=original_graph
    return negatives,hashlib.sha256(ast.get_source_segment(text,method).encode()).hexdigest()


def check():
    provider=load(H/(P+'provider-v1.py'),'_native_graph2_provider')
    worker=load(H/(P+'worker-v1.py'),'_native_graph2_worker')
    controller=load(H/(P+'controller-v1.py'),'_native_graph2_controller')
    prep=load(H/(P+'prepare-v1.py'),'_native_graph2_prepare').build()
    provider.passive_source();provider.startup_source(prep['source_sha256'][str(provider.STARTUP)])
    ns=worker.namespace();code,seams=ns['fork_source']();ast.parse(code)
    assert 'check_realized=_graph_head' in code and "'E2B_DECODE_GRAPH_ARM':'graph'" in code
    run_source=worker.source()
    assert '_graph_head=_graph_check_head,' in run_source and ns['run'].__globals__['_graph_check_head'] is worker.check_head
    old=ns['actor_command'].__globals__  # Actual final compiled namespace is retained.
    assert ns['PREPARATION']==H/(P+'preparation-v1.json') and ns['PREFIX']==P
    original_argv=['python','actor','--worker-extension-cls',P+'runtime-v1.NativeM2Witness','--max-num-seqs','6','--enforce-eager']
    actual=worker.actor_command(lambda packet:list(original_argv),{})
    assert '--enforce-eager' not in actual and json.loads(actual[-1])==worker.GRAPH_CONFIG
    assert actual[:len(original_argv)-1]==original_argv[:-1]
    asserts=0
    rejects(lambda:worker.actor_command(lambda packet:['python','actor','--enforce-eager','--max-num-seqs','1'],{}));asserts+=1
    fields=dict(realized_head_dtype='torch.float32',realized_soft_cap=30.,realized_scale=1.,realized_logits_as_input=False,
        top_hf_head_dtype='float32',text_hf_head_dtype='float32',language_hf_head_dtype='float32',head_weight_dtype='torch.bfloat16',
        head_weight_shape=[262144,1536],classic_runner=True,enforce_eager=False,async_scheduling=False,max_model_len=32768,
        decode_graph=dict(arm='graph',compilation_mode=0,cudagraph_mode='FULL_DECODE_ONLY',capture_sizes=[1,2],max_capture_size=2,
            specialize_lora=True,warmups=1,max_loras=1,specialize_active_lora=False,breakable='0',estimate_applied='1',
            startup_observer_restored=True,startup_observations=[dict(method='profile_cudagraph_memory',original_called_once=True,returned_bytes=1),
                dict(method='capture_model',original_called_once=True,returned_bytes=1)]))
    original_sha=hashlib.sha256(provider.STARTUP.read_bytes()).hexdigest()
    fields['decode_graph'].update(startup_original_source_sha256=original_sha,
        startup_generated_source_sha256=hashlib.sha256(provider.startup_source(original_sha).encode()).hexdigest(),
        passive_provider_original_source_sha256=provider.PASSIVE_SHA,
        passive_provider_generated_source_sha256=hashlib.sha256(provider.passive_source().encode()).hexdigest(),
        graph_provider_sha256=hashlib.sha256(Path(provider.__file__).read_bytes()).hexdigest())
    assert worker.check_head(fields) is fields
    import copy
    for field,value in [('capture_sizes',[1]),('startup_observer_restored',False),('cudagraph_mode','NONE'),
                        ('startup_generated_source_sha256','f'*64)]:
        bad=copy.deepcopy(fields);bad['decode_graph'][field]=value;rejects(lambda:worker.check_head(bad));asserts+=1
    bad=copy.deepcopy(fields);bad['enforce_eager']=True;rejects(lambda:worker.check_head(bad));asserts+=1
    negative,native_sha=native_controls(provider)
    source=provider.passive_source()
    assert 'frame[\'forward\'](logits,sampling_metadata,predict_bonus_token,logprobs_mode_override)' in source
    assert 'return result' in source and 'get_state(' not in source and '.item(' not in source and '.cpu(' not in source
    controller.namespace()  # Exact old request/selected-q/commit checks remain byte-inverse.
    oldargv=sys.argv
    try:
        sys.argv=[str(H/(P+'worker-v1.py'))]
        ns['main']()
    finally:sys.argv=oldargv
    assert 'torch' not in sys.modules and 'vllm' not in sys.modules
    return dict(schema='e2b_native_M2_passive_graph2_source_proof_v1',passed=True,gates=8,negative_controls=negative+asserts,
        source_count=prep['source_count'],native_wrapper_call_body_sha256=native_sha,
        strict_RAM_leaves=['native graph replay API','native offloader sync','native context/CPU batch descriptors','native runnable output'],
        scope='Installed exact native wrapper replay/fallback source plus actual owned attach/restore/gate/namespace/config/defaultoff; actual graph capture/runtime/fit not executed',
        actual_framework_GPU_payload_archive_network_service_queue_actions=0,dispatch_allowed=False,
        actual_graph_replay_earned=False,graph_arithmetic_qualified=False,quality_qualified=False,whole_cycle=False,
        remaining_gates=prep['remaining_gates'])


if __name__=='__main__':
    began=time.monotonic();result=check();result.update(CPU_seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (H/(P+'proof-v1.json')).open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(result,sort_keys=True))
