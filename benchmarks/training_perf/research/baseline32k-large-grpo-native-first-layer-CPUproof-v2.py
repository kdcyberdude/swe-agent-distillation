"""Early native auxiliary setup/source inverse plus calibration paths; CPU-only."""
import ast
import copy
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace as S
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v2')
controller=__import__('baseline32k-large-grpo-native-first-layer-controller-v2')
root=__import__('baseline32k-large-grpo-native-first-layer-root-v2')
require=runtime.require

def rejects(function):
    try:function()
    except ValueError:return
    raise AssertionError('Protected mutation accepted')

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 bounded metadata proof')
    start=time.monotonic();fixture=root.fixture();runtime.write(runtime.FIXTURE,fixture)
    require(runtime.install_source.replace(runtime.after,runtime.before,1)==runtime.original_install_source,
        'Complete install inverse: only already-configured auxiliary state assertion changed')
    for name in ('body_install','body_uninstall','original_run','host_run','uninstall','run_native'):
        require(getattr(runtime,name).__code__ is getattr(runtime.prior,name).__code__
            and getattr(runtime,name).__globals__ is vars(runtime),'Actual body/host/calibration code and private route retained')
    require({k:v for k,v in runtime.engine_options().items() if k!='worker_cls'}==runtime.prior.engine_options(),
        'Early worker is sole additional native engine option')
    site=runtime.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    args=ast.parse((site/'engine/arg_utils.py').read_bytes())
    cls=next(n for n in args.body if isinstance(n,ast.ClassDef) and n.name=='EngineArgs')
    require('worker_cls' in {n.target.id for n in cls.body if isinstance(n,ast.AnnAssign)},'Actual native custom-worker string API')
    require('class TorchCompileWithNoGuardsWrapper' in (site/'compilation/wrapper.py').read_text(),
        'Early setup required by actual no-guards compile wrapper')
    require('resolve_obj_by_qualname' in (site/'v1/worker/worker_base.py').read_text(),
        'Actual native worker qualification resolver')
    worker_tree=ast.parse(runtime.EARLY_WORKER.read_bytes())
    worker_cls=next(n for n in worker_tree.body if isinstance(n,ast.ClassDef))
    events=[]
    model=S(aux_hidden_state_layers=(),fast_prefill_enabled=False)
    outer=S(language_model=S(model=model),set_aux_hidden_state_layers=lambda x:
        (events.append('aux_configure'),setattr(model,'aux_hidden_state_layers',tuple(x))))
    runner=S(model=outer,speculative_config=None,use_aux_hidden_state_outputs=False)
    class NativeWorker:
        def load_model(self,*,load_dummy_weights=False):
            require(load_dummy_weights is False,'Original native load kwargs retained');events.append('native_load')
            self.model_runner=runner;self.use_v2_model_runner=True
    namespace={'Worker':NativeWorker}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[worker_cls],type_ignores=[])),str(runtime.EARLY_WORKER)+':CPUmetadata_only','exec'),namespace)
    namespace['NativeFirstLayerWorker']().load_model()
    require(events==['native_load','aux_configure'] and model.aux_hidden_state_layers==(0,1)
        and runner.use_aux_hidden_state_outputs is True,'Actual private method delegates load before auxiliary setup')
    gpu_worker=ast.parse((site/'v1/worker/gpu_worker.py').read_bytes())
    native_cls=next(n for n in gpu_worker.body if isinstance(n,ast.ClassDef) and n.name=='Worker')
    load=next(n for n in native_cls.body if isinstance(n,ast.FunctionDef) and n.name=='load_model')
    require(not any(isinstance(n,ast.Attribute) and n.attr in ('profile_run','compile_or_warm_up_model','initialize_from_config')
        for n in ast.walk(load)),'Actual native load phase precedes profiling/cache initialization/compilation phases')
    plan=dict(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        gpus=list(range(6)),active_model_gpu=5,cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        source_sha256={str(controller.ENTRY):runtime.sha(controller.ENTRY),
            str(Path(runtime.__file__).resolve()):runtime.sha(runtime.__file__),str(runtime.FIXTURE):runtime.sha(runtime.FIXTURE)})
    controller.validate(plan)
    for key in runtime.operation():
        wrong=copy.deepcopy(plan);wrong['operation'][key]='MUTATED';rejects(lambda:controller.validate(wrong))
    # Exercise actual observer metadata setup/restore with precompile auxiliary state.
    old=sys.modules.get('torch');sys.modules['torch']=S(bfloat16='BF16')
    layer=S(self_attn=S(attn=S(attn_backend=S(get_name=lambda:'TRITON_ATTN')),
        qkv_proj=S(scheme=S(kernel=type('MarlinLinearKernel',(),{})()))))
    model.layers=[layer]*60
    runner.batch_sharder=None;runner.sample=lambda *x:None;runner.sample_tokens=lambda *x:None
    runner.lora_manager=S(list_adapters=lambda:[])
    runner.vllm_config=S(model_config=S(dtype='BF16',quantization='compressed-tensors',max_model_len=32768),
        parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=1),
        scheduler_config=S(max_num_batched_tokens=1024,max_num_seqs=1),
        cache_config=S(block_size=16,enable_prefix_caching=True,kv_cache_memory_bytes=4831838208))
    worker=S(model_runner=runner,use_v2_model_runner=True)
    original_sample,original_tokens=runner.sample,runner.sample_tokens
    runtime.install(worker,dict(fixture=fixture,output='/not-executed'))
    runtime.uninstall(worker)
    require(runner.sample is original_sample and runner.sample_tokens is original_tokens
        and model.aux_hidden_state_layers==(0,1) and runner.use_aux_hidden_state_outputs,
        'Actual observer restores original precompiled auxiliary configuration')
    if old is None:del sys.modules['torch']
    else:sys.modules['torch']=old
    saved=dict(os.environ)
    with tempfile.TemporaryDirectory(prefix='native-aux-cache-CPUproof-') as temp:
        out=Path(temp)/'worker';out.mkdir()
        rpc,identity=controller.environment(out)
        require(os.environ['VLLM_CACHE_ROOT']==str(out/'cache/vllm')
            and os.environ['TORCHINDUCTOR_CACHE_DIR']==str(out/'cache/inductor'),
            'Actual new native/AOT caches isolated from non-aux compiled artifacts')
        controller.cleanup_rpc(rpc,identity)
    os.environ.clear();os.environ.update(saved)
    paths=[]
    for q,hidden,hits,passed in ((-.20557022094726562,runtime.operation()['native_control_final_hidden_sha256'],1216,True),
        (-1.95089,runtime.operation()['native_control_final_hidden_sha256'],1216,False),
        (-.20557022094726562,'changed',1216,False),(-.20557022094726562,runtime.operation()['native_control_final_hidden_sha256'],0,False)):
        events=[]
        with tempfile.TemporaryDirectory(prefix='native-aux-terminal-CPUproof-') as temp:
            out=Path(temp)
            class Engine:
                def __init__(self,**kwargs):
                    require(kwargs==runtime.engine_options(),'Exact new early-worker engine kwargs');events.append('constructor')
                    self.llm_engine=S(engine_core=S(shutdown=lambda timeout:events.append('shutdown')))
                def reset_prefix_cache(self):events.append('reset');return True
                def collective_rpc(self,function,timeout,args=()):
                    if function is runtime.install:events.append('install');return [dict(installed=True)]
                    require(function is runtime.uninstall,'Only original observer restoration');events.append('uninstall');return [dict(restored_original_sample=True)]
                def generate(self,prompts,params,use_tqdm):
                    length=len(prompts[0]['prompt_token_ids'])
                    if length==1240:events.append('warm');cached=0
                    else:
                        require(length==1610,'Exact native target prefix');events.append('target');cached=hits
                        runtime.write(out/'native-body-witness.json',dict(native_q=q,BF16_hidden_sha256=hidden,
                            postsoftcap_sampler_logits_sha256=fixture['historical_native_postsoftcap_sampler_logits_sha256'],
                            final_chunk_computed_tokens=1216,final_chunk_scheduled_tokens=394))
                        runtime.write(out/'native-first-layer-witness.json',dict(boundaries=[dict(boundary=0),dict(boundary=1)]))
                    return [S(outputs=[S(token_ids=[7])],num_cached_tokens=cached)]
            if passed:require(runtime.run_native(out,fixture,Engine,lambda **x:x)['native_first_layer_observation_calibrated'],'Matched terminal calibration')
            else:rejects(lambda:runtime.run_native(out,fixture,Engine,lambda **x:x))
            require(runtime.read(out/'native-first-layer-calibration.json')['layer_attribution_admitted'] is passed,
                'Actual calibration receipt precedes throw')
            require(events==['constructor','reset','warm','install','target','uninstall','shutdown'],'Cleanup preserved on all calibration paths')
            paths.append(dict(expected_pass=passed,events=events))
    import torch
    require(not torch.cuda.is_initialized(),'Actual new callback codec proof remains CPU only')
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    old=os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION');os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    try:
        wire=(0,1,'collective_rpc',(runtime.install,30,({'fixture':fixture,'output':'/not-executed'},),None))
        require(MsgpackDecoder().decode(MsgpackEncoder().encode(wire))[3][0] is runtime.install,'Actual native new-module callable identity')
    finally:
        if old is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']=old
    require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30,'CPU≤2GiB RSS, no model allocation')
    proof=dict(passed=True,checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,CPU_affinity=[45],
        GPU_framework_calls=0,CUDA_initialized=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        actual_early_worker_source_and_metadata_order=True,actual_precompiled_observer_restore=True,
        native_AOT_cache_scope_isolated=True,source_inverse_single_initial_guard=True,
        actual_native_codec_new_module_identity=True,protected_operation_mutations=len(runtime.operation()),
        calibration_protocol_paths=paths,native_compile_and_auxiliary_tensor_execution=False,
        protocol_facades_are_not_tensor_or_q_measurements=True,numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(path):runtime.sha(path) for path in (Path(__file__).resolve(),Path(runtime.__file__).resolve(),
            controller.ENTRY,Path(root.__file__).resolve(),runtime.EARLY_WORKER,site/'v1/worker/gpu_worker.py',site/'compilation/wrapper.py')})
    runtime.write(root.PROOF,proof);print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
