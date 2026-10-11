"""Actual CPU cache-slot observation, native callback codec and cleanup contracts."""
import copy
import os
from pathlib import Path
import resource
import tempfile
import time
from types import SimpleNamespace as S
runtime=__import__('baseline32k-large-grpo-native-KV-runtime-v1')
controller=__import__('baseline32k-large-grpo-native-KV-controller-v1')
root=__import__('baseline32k-large-grpo-native-KV-root-v1')
def rejects(function):
    try:function()
    except ValueError:return
    raise AssertionError('Protected mutation accepted')
def main():
    runtime.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 no GPU proof')
    start=time.monotonic();fixture=root.fixture();runtime.write(runtime.FIXTURE,fixture)
    runtime.require(runtime.engine_options()==runtime.prior.engine_options(),'Actual BODY5 engine kwargs unchanged; no early worker or auxiliary config')
    for name in ('validate','source_admission','leases','environment','cleanup_rpc','execute','main'):
        runtime.require(getattr(controller,name).__code__ is getattr(controller.prior,name).__code__,
            'Original actual queue/controller/PAID_CACHE protocol retained')
    runtime.require(runtime.body_install.__code__ is runtime.prior.install.__code__
        and runtime.body_uninstall.__code__ is runtime.prior.uninstall.__code__
        and runtime.host_run.__code__ is runtime.prior.run_native.__code__
        and runtime.original_run.__code__ is runtime.prior.original_run.__code__,
        'Earned BODY5 original model/head/warm/cache/cleanup function bodies retained')
    import torch
    runtime.require(not torch.cuda.is_initialized(),'CPU tensors/codec only')
    cache=torch.arange(4*16*16*512,dtype=torch.float32).to(torch.bfloat16).reshape(4,16,16,512)
    attention=S(kv_cache=cache,layer_name='model.language_model.layers.0.self_attn.attn',
        attn_backend=S(get_name=lambda:'TRITON_ATTN'),kv_sharing_target_layer_name=None,kv_cache_dtype='auto',
        _k_scale=torch.tensor(1.),_v_scale=torch.tensor(1.))
    layer=S(self_attn=S(attn=attention,qkv_proj=S(scheme=S(kernel=type('MarlinLinearKernel',(),{})()))))
    model=S(layers=[layer]*60,aux_hidden_state_layers=())
    metadata=S(use_cascade=False,slot_mapping=torch.tensor([41]),block_table=torch.zeros((1,101),dtype=torch.int32))
    metadata.block_table[0,100]=2
    batch=S(num_reqs=1,num_draft_tokens=0,positions=torch.tensor([1609]),logits_indices=torch.tensor([0]),
        req_ids=['CPU_metadata_only'],num_computed_tokens_np=[1216],num_scheduled_tokens=[394])
    state=S(input_batch=batch,attn_metadata={attention.layer_name:metadata},
        slot_mappings_by_layer={attention.layer_name:torch.tensor([41])})
    runner=S(model=S(language_model=S(model=model)),execute_model_state=state,use_aux_hidden_state_outputs=False,
        speculative_config=None,batch_sharder=None,lora_manager=S(list_adapters=lambda:[]),
        vllm_config=S(model_config=S(dtype=torch.bfloat16,quantization='compressed-tensors',max_model_len=32768),
            parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=1),
            scheduler_config=S(max_num_batched_tokens=1024,max_num_seqs=1),
            cache_config=S(block_size=16,enable_prefix_caching=True,kv_cache_memory_bytes=4831838208)))
    events=[];runner.sample=lambda *x:events.append('original_sample')
    runner.sample_tokens=lambda *x:events.append('original_sample_tokens')
    worker=S(model_runner=runner,use_v2_model_runner=True)
    original,original_tokens=runner.sample,runner.sample_tokens
    with tempfile.TemporaryDirectory(prefix='native-KV-CPUproof-') as temp:
        config=dict(fixture=fixture,output=temp)
        runtime.install(worker,config)
        runner.sample_tokens(None)
        witness=runtime.read(Path(temp)/'native-layer0-KV-witness.json')
        raw=runtime.bytes_of(torch,cache[2,:,9,:])
        runtime.require(witness['actual_slot']==41 and witness['actual_block']==2
            and witness['actual_block_token_offset']==9 and witness['BF16_KV_hex']==raw.hex(),
            'Actual native-layout slot/block/query observer on represented CPU tensor facade')
        runtime.uninstall(worker)
        runtime.require(events==['original_sample_tokens'] and runner.sample is original
            and runner.sample_tokens is original_tokens and not hasattr(runner,'_KV_original_tokens'),
            'Actual callback delegates original token sampler once and restores both sample hooks')
    with tempfile.TemporaryDirectory(prefix='native-KV-slot-reject-') as temp:
        metadata.block_table[0,100]=1
        rejects(lambda:runtime.retain_KV(torch,runner,state,dict(fixture=fixture,output=temp)))
        metadata.block_table[0,100]=2
        runtime.require(not (Path(temp)/'native-layer0-KV-witness.json').exists(),'Incorrect actual cache correspondence rejected before witness')
    plan=dict(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        gpus=list(range(6)),active_model_gpu=5,cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        source_sha256={str(controller.ENTRY):runtime.sha(controller.ENTRY),str(Path(runtime.__file__).resolve()):runtime.sha(runtime.__file__),
            str(runtime.FIXTURE):runtime.sha(runtime.FIXTURE)})
    controller.validate(plan)
    for key in runtime.operation():
        wrong=copy.deepcopy(plan);wrong['operation'][key]='MUTATED';rejects(lambda:controller.validate(wrong))
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    prior=os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION');os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    try:
        value=(0,1,'collective_rpc',(runtime.install,30,({'fixture':fixture,'output':'/not-executed'},),None))
        runtime.require(MsgpackDecoder().decode(MsgpackEncoder().encode(value))[3][0] is runtime.install,
            'Actual native codec roundtrip of new local callback module identity')
    finally:
        if prior is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']=prior
    runtime.require(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30,'CPU≤2GiB/no CUDA')
    paths=[Path(__file__).resolve(),Path(runtime.__file__).resolve(),controller.ENTRY,Path(root.__file__).resolve()]
    proof=dict(passed=True,checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,CPU_affinity=[45],
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_framework_calls=0,CUDA_initialized=False,
        original_BODY5_engine_model_return_and_cache_route_unchanged=True,
        actual_CPU_represented_cache_slot_and_disagreement_paths=True,actual_install_restore_original_sampler=True,
        actual_new_callback_native_codec_roundtrip=True,protected_operation_mutations=len(runtime.operation()),
        tensors_are_CPU_geometry_facades_not_native_model_KV=True,actual_GPU_KV_or_q_calibration_executed=False,
        numerical_qualified=False,training_quality_qualified=False,source_sha256={str(path):runtime.sha(path) for path in paths})
    runtime.write(root.PROOF,proof);print(runtime.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
