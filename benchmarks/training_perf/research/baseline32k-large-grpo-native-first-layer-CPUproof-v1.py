"""Native auxiliary interfaces, observer restore and calibration guards; no model/GPU."""
import ast
import copy
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from contextlib import nullcontext
from types import SimpleNamespace as S
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v1')
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v1')
root=__import__('baseline32k-large-grpo-native-first-layer-root-v1')
require=runtime.require

def rejects(function):
    try:function()
    except ValueError:return
    raise AssertionError('Protected mutation accepted')

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 source/metadata proof only')
    start=time.monotonic();fixture=root.fixture();runtime.write(runtime.FIXTURE,fixture)
    for name in ('body_install','body_uninstall'):
        require(getattr(runtime,name).__code__ is getattr(runtime.prior,{'body_install':'install','body_uninstall':'uninstall'}[name]).__code__,
            'Actual prior-executed native body observer code unchanged')
    require(runtime.host_run.__code__ is runtime.prior.run_native.__code__
        and runtime.original_run.__code__ is runtime.prior.original_run.__code__
        and runtime.engine_options()==runtime.prior.engine_options(),'Warm cache/body/head/sampling run source unchanged')
    for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
        require(getattr(controller,name).__code__ is getattr(controller.prior,name).__code__,'Actual owned controller gates unchanged')
    require(root.admit.__code__.co_code==root.prior.admit.__code__.co_code
        and sum(a!=b for a,b in zip(root.admit.__code__.co_consts,root.prior.admit.__code__.co_consts))==3,
        'Only three root admission path constants changed')
    site=runtime.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    interfaces=(site/'model_executor/models/interfaces.py').read_text()
    model=(site/'model_executor/models/gemma4.py').read_text()
    runner_source=(site/'v1/worker/gpu/model_runner.py').read_text()
    require('def set_aux_hidden_state_layers(' in interfaces and 'def _maybe_add_hidden_state(' in interfaces
        and 'aux_hidden_states.append(value)' in interfaces,'Actual native auxiliary-output API exists')
    require('return hidden_states, None' in model and 'return hidden_states, aux_hidden_states' in model,
        'Actual dense residual and auxiliary-output return shapes')
    require('hidden_states, aux_hidden_states = model_output' in runner_source
        and 'self.execute_model_state = None' in runner_source and 'aux_hidden_states = self.execute_model_state.aux_hidden_states' in runner_source,
        'Actual native runner tuple handling and pre-clear auxiliary state seam')
    plan=dict(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        gpus=list(range(6)),active_model_gpu=5,cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        source_sha256={str(controller.ENTRY):runtime.sha(controller.ENTRY),
            str(Path(runtime.__file__).resolve()):runtime.sha(runtime.__file__),str(runtime.FIXTURE):runtime.sha(runtime.FIXTURE)})
    controller.validate(plan)
    for key in runtime.operation():
        wrong=copy.deepcopy(plan);wrong['operation'][key]='MUTATED';rejects(lambda:controller.validate(wrong))
    old=sys.modules.get('torch');sys.modules['torch']=S(bfloat16='BF16',inference_mode=lambda:nullcontext())
    layer=S(self_attn=S(attn=S(attn_backend=S(get_name=lambda:'TRITON_ATTN')),
        qkv_proj=S(scheme=S(kernel=type('MarlinLinearKernel',(),{})()))))
    native=S(layers=[layer]*60,aux_hidden_state_layers=(),fast_prefill_enabled=False)
    outer=S(language_model=S(model=native),set_aux_hidden_state_layers=lambda x:setattr(native,'aux_hidden_state_layers',tuple(x)))
    cfg=S(model_config=S(dtype='BF16',quantization='compressed-tensors',max_model_len=32768),
        parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=1),
        scheduler_config=S(max_num_batched_tokens=1024,max_num_seqs=1),
        cache_config=S(block_size=16,enable_prefix_caching=True,kv_cache_memory_bytes=4831838208))
    runner=S(batch_sharder=None,sample=lambda *a:None,sample_tokens=lambda *a:None,
        model=outer,vllm_config=cfg,lora_manager=S(list_adapters=lambda:[]),
        speculative_config=None,use_aux_hidden_state_outputs=False)
    worker=S(use_v2_model_runner=True,model_runner=runner)
    original_sample,original_tokens=runner.sample,runner.sample_tokens
    require(runtime.install(worker,dict(fixture=fixture,output='/not-executed'))['installed']
        and native.aux_hidden_state_layers==(0,1) and runner.use_aux_hidden_state_outputs is True,
        'Actual observer install reaches auxiliary flag/layer API without tensor execution')
    restored=runtime.uninstall(worker)
    require(restored['restored_auxiliary_output_configuration'] and runner.sample is original_sample
        and runner.sample_tokens is original_tokens and native.aux_hidden_state_layers==()
        and runner.use_aux_hidden_state_outputs is False,'Actual complete observer/flag restoration')
    native.fast_prefill_enabled=True
    rejects(lambda:runtime.install(worker,dict(fixture=fixture,output='/not-executed')))
    require(runner.sample is original_sample and native.aux_hidden_state_layers==(),
        'Rejected installation rolls back original body observer')
    if old is None:del sys.modules['torch']
    else:sys.modules['torch']=old
    paths=[]
    for q,hidden,hits,passed in ((-.20557022094726562,runtime.operation()['native_control_final_hidden_sha256'],1216,True),
        (-1.95089,runtime.operation()['native_control_final_hidden_sha256'],1216,False),
        (-.20557022094726562,'changed_hidden',1216,False),
        (-.20557022094726562,runtime.operation()['native_control_final_hidden_sha256'],0,False)):
        events=[]
        with tempfile.TemporaryDirectory(prefix='native-aux-CPUproof-') as temp:
            out=Path(temp)
            class Engine:
                def __init__(self,**kwargs):
                    require(kwargs==runtime.engine_options(),'Same engine math/config');events.append('constructor')
                    self.llm_engine=S(engine_core=S(shutdown=lambda timeout:events.append('shutdown')))
                def reset_prefix_cache(self):events.append('reset');return True
                def collective_rpc(self,function,timeout,args=()):
                    if function is runtime.install:events.append('install');return [dict(installed=True)]
                    require(function is runtime.uninstall,'Only restoration RPC');events.append('uninstall');return [dict(restored_original_sample=True)]
                def generate(self,prompts,params,use_tqdm):
                    length=len(prompts[0]['prompt_token_ids']);require(length in (1240,1610),'Exact prefix lengths')
                    if length==1240:events.append('warm');cached=0
                    else:
                        events.append('target');cached=hits
                        runtime.write(out/'native-body-witness.json',dict(native_q=q,BF16_hidden_sha256=hidden,
                            postsoftcap_sampler_logits_sha256=fixture['historical_native_postsoftcap_sampler_logits_sha256'],
                            final_chunk_computed_tokens=1216,final_chunk_scheduled_tokens=394))
                        runtime.write(out/'native-first-layer-witness.json',dict(boundaries=[dict(boundary=0),dict(boundary=1)]))
                    return [S(outputs=[S(token_ids=[7])],num_cached_tokens=cached)]
            if passed:require(runtime.run_native(out,fixture,Engine,lambda **x:x)['native_first_layer_observation_calibrated'],'Matched actual terminal protocol')
            else:rejects(lambda:runtime.run_native(out,fixture,Engine,lambda **x:x))
            value=runtime.read(out/'native-first-layer-calibration.json')
            require(value['layer_attribution_admitted'] is passed,'Calibration receipt retained before rejection')
            require(events==['constructor','reset','warm','install','target','uninstall','shutdown'],'Original cleanup lifecycle preserved')
            paths.append(dict(expected_calibration_pass=passed,events=events))
    import torch
    require(not torch.cuda.is_initialized(),'Actual codec import remains CPU only')
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    old=os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION');os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    try:
        wire=(0,1,'collective_rpc',(runtime.install,30,({'fixture':fixture,'output':'/not-executed'},),None))
        require(MsgpackDecoder().decode(MsgpackEncoder().encode(wire))[3][0] is runtime.install,
            'Actual native callback transport preserves new observer module identity')
    finally:
        if old is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']=old
    require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30,'CPU≤2GiB RSS, no model allocation')
    proof=dict(passed=True,checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,CPU_affinity=[45],
        GPU_framework_calls=0,CUDA_initialized=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        original_native_math_code_identity=True,actual_auxiliary_source_interfaces=True,
        actual_install_restore_and_reject_rollback=True,actual_native_codec_observer_identity=True,
        calibration_protocol_paths=paths,protected_operation_mutations=len(runtime.operation()),
        native_compilation_and_auxiliary_tensor_path_executed=False,protocol_facades_are_not_tensor_or_q_measurements=True,
        numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(path):runtime.sha(path) for path in (Path(__file__).resolve(),Path(runtime.__file__).resolve(),
            controller.ENTRY,Path(root.__file__).resolve(),site/'model_executor/models/interfaces.py',site/'v1/worker/gpu/model_runner.py')})
    runtime.write(root.PROOF,proof);print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
