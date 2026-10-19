"""Read-only loaded-state RPC; never overrides native model execution."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

from inference_e2b_native_identity import E2BNativeIdentity


def tensor_records(model):
    import torch
    rows=[]
    for kind,items in [('parameter',model.named_parameters()),('buffer',model.named_buffers())]:
        for name,value in items:
            if value.layout!=torch.strided:raise ValueError('The original dense E2B probe requires strided tensors')
            copied=value.detach().to(device='cpu').contiguous().reshape(-1).view(torch.uint8)
            rows.append(dict(kind=kind,name=name,dtype=str(value.dtype),device_type=value.device.type,shape=list(value.shape),
                stride=list(value.stride()),bytes=copied.numel(),sha256=hashlib.sha256(copied.numpy()).hexdigest()))
    return rows


def logical_input_snapshot(batch,prompt,generated):
    if not prompt or not generated:raise ValueError('Require the actual request and its own generated response')
    values=batch.token_ids_cpu;expected=prompt+generated[:-1]
    if len(expected)>values.shape[1]:raise ValueError('Probe request exceeds the native input buffer')
    rows=[]
    for index in range(values.shape[0]):
        if values[index,:len(prompt)].tolist()!=prompt:continue
        observed=values[index,:len(expected)]
        rows.append(dict(slot=index,prompt_tokens=len(prompt),checked_logical_tokens=len(expected),
            declared_prompt_tokens=int(batch.num_prompt_tokens[index]),declared_tokens_no_spec=int(batch.num_tokens_no_spec[index]),
            prompt_prefix_matches=True,own_prompt_and_consumed_response_prefix_match=observed.tolist()==expected,
            logical_prefix_sha256=hashlib.sha256(observed.tobytes()).hexdigest()))
    return dict(matching_slots=rows,active_request_count=batch.num_reqs,
        scope='Persistent CPU logical-token buffer after completion; matching rows can include retired slots. This does not prove every prompt chunk consumed on GPU. No unmatched/uninitialized rows or raw token bytes exported.')


def logical_input_snapshot_v2(state,prompt,generated):
    if not prompt or not generated:raise ValueError('Require the actual request and its own generated response')
    values=state.all_token_ids.gpu.detach().to(device='cpu');expected=prompt+generated[:-1];full=prompt+generated
    if len(full)>values.shape[1]:raise ValueError('Probe request exceeds the native V2 token buffer')
    rows=[]
    for index in range(values.shape[0]):
        if values[index,:len(prompt)].tolist()!=prompt:continue
        observed=values[index,:len(expected)].contiguous()
        rows.append(dict(slot=index,prompt_tokens=len(prompt),checked_logical_tokens=len(expected),
            declared_prompt_tokens=int(state.prompt_len.np[index]),declared_tokens_no_spec=int(state.total_len.gpu[index].item()),
            declared_computed_tokens=int(state.num_computed_tokens.gpu[index].item()),prompt_prefix_matches=True,
            own_prompt_and_consumed_response_prefix_match=observed.tolist()==expected,
            own_prompt_and_full_response_prefix_match=values[index,:len(full)].tolist()==full,
            logical_prefix_sha256=hashlib.sha256(observed.numpy().tobytes()).hexdigest()))
    return dict(matching_slots=rows,active_request_count=state.num_reqs,
        scope='Persistent V2 RequestState GPU/UVA logical-token buffer after completion; matching rows may be retired. Full stored output includes the final sampled token, which need not have been consumed by the model. Does not prove every past GPU input. No unmatched rows or raw token bytes exported; no staged writes applied.')


def runner_input_snapshot(worker,prompt,generated):
    runner=worker.model_runner
    if worker.use_v2_model_runner:
        return logical_input_snapshot_v2(runner.req_states,prompt,generated),int(runner.input_buffers.input_ids[0].item())
    return logical_input_snapshot(runner.input_batch,prompt,generated),int(runner.input_ids.gpu[0].item())


def public_settings(worker):
    import torch
    sections={
        'model_config':['dtype','quantization','max_model_len','seed','enforce_eager','disable_cascade_attn','disable_sliding_window','logprobs_mode'],
        'parallel_config':['tensor_parallel_size','pipeline_parallel_size','data_parallel_size','data_parallel_rank','data_parallel_index',
            'data_parallel_rank_local','distributed_executor_backend','disable_custom_all_reduce','worker_cls','worker_extension_cls'],
        'cache_config':['cache_dtype','block_size','enable_prefix_caching','gpu_memory_utilization','kv_sharing_fast_prefill','num_gpu_blocks','sliding_window'],
        'scheduler_config':['max_num_seqs','max_num_batched_tokens','async_scheduling','enable_chunked_prefill','scheduler_cls','scheduler_reserve_full_isl'],
        'compilation_config':['mode','custom_ops','ir_enable_torch_wrap','cudagraph_mode','cudagraph_capture_sizes','inductor_compile_config','pass_config'],
        'kernel_config':['ir_op_priority','linear_backend','moe_backend','enable_flashinfer_autotune']}
    def value(item):
        if item is None or isinstance(item,(str,bool,int,float)):return item
        if isinstance(item,(list,tuple)):return [value(v) for v in item]
        if isinstance(item,dict):return {str(k):value(v) for k,v in item.items()}
        return str(item)
    config=worker.vllm_config;result={name:{key:value(getattr(getattr(config,name),key,'<absent>')) for key in keys} for name,keys in sections.items()}
    result['reasoning_config']=value(config.reasoning_config)
    result['torch']=dict(version=torch.__version__,git_version=torch.version.git_version,cuda=torch.version.cuda,
        default_dtype=str(torch.get_default_dtype()),float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        matmul={key:getattr(torch.backends.cuda.matmul,key,'<absent>') for key in ['allow_tf32','allow_bf16_reduced_precision_reduction','allow_fp16_reduced_precision_reduction','allow_fp16_accumulation']})
    result['environment']={key:os.environ.get(key) for key in ['CUDA_VISIBLE_DEVICES','VLLM_ENABLE_V1_MULTIPROCESSING','VLLM_BATCH_INVARIANT',
        'VLLM_USE_V2_MODEL_RUNNER','CUBLAS_WORKSPACE_CONFIG','NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']}
    return result


class E2BNativeStateProbe(E2BNativeIdentity):
    def e2b_native_state(self,target_uuid,prompt,generated):
        identity=self.e2b_native_identity()
        if identity['uuid']!=target_uuid:return dict(uuid=identity['uuid'],skipped=True)
        if (identity['uuid']!='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67' or
                (identity['dtype'],identity['quantization'],identity['context_length'],identity['seed'],identity['enforce_eager'])!=('torch.bfloat16',None,32768,42,False) or
                (identity['tensor_parallel'],identity['pipeline_parallel'])!=(1,1)):
            raise ValueError('Probe only the original BF16 E2B control on physical GPU1')
        config=self.model_config.hf_text_config
        if self.lora_config is not None or (config.model_type,config.hidden_size,config.num_hidden_layers,config.vocab_size)!=('gemma4_text',1536,35,262144):
            raise ValueError('Preserve the original E2B text architecture without adapters')
        import torch
        began=time.monotonic_ns();torch.cuda.synchronize();model=self.get_model();logical,first=runner_input_snapshot(self,prompt,generated)
        settings=public_settings(self);settings['runtime']=dict(use_v2_model_runner=self.use_v2_model_runner,
            model_runner_class=type(self.model_runner).__module__+'.'+type(self.model_runner).__qualname__)
        result=dict(identity=identity,model_class=type(model).__module__+'.'+type(model).__qualname__,settings=settings,
            tensors=tensor_records(model),logical_input=logical,persistent_GPU_input_first_token=first,before_ns=began)
        directory=Path(self.model_config.model)
        result['public_model_file_sha256']={name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in ['config.json','generation_config.json'] if (directory/name).is_file()}
        base=Path(importlib.util.find_spec('vllm').origin).parent
        names=['model_executor/models/gemma4.py','model_executor/models/gemma4_mm.py','model_executor/layers/layernorm.py',
            'model_executor/layers/linear.py','v1/worker/gpu_model_runner.py','v1/worker/gpu_input_batch.py','v1/sample/sampler.py',
            'v1/worker/gpu/model_runner.py','v1/worker/gpu/states.py','v1/worker/gpu/input_batch.py','v1/worker/gpu/buffer_utils.py',
            'v1/worker/gpu_worker.py','config/vllm.py']
        result['native_source_sha256']={name:hashlib.sha256((base/name).read_bytes()).hexdigest() if (base/name).is_file() else None for name in names}
        result.update(after_ns=time.monotonic_ns(),scope='Read-only post-response observation of native loaded tensors, selected public settings and persistent input buffers. Supports actual V1 CPU and V2 RequestState GPU/UVA schemas. No native init/load/forward/execute/sampling override. Only GPU1 copies tensor bytes to CPU for hashing; no weights or raw unmatched buffers exported. Identical response reproduction is required before interpreting this diagnostic; no quality/speed promotion or proof of complete GPU input history.')
        folder=Path(os.environ['ADK_NATIVE_STATE_DIR']);folder.mkdir(parents=True,exist_ok=True)
        path=folder/'state.json';path.write_text(json.dumps(result,indent=2)+'\n')
        return dict(uuid=identity['uuid'],skipped=False,report=str(path),tensors=len(result['tensors']),bytes=sum(r['bytes'] for r in result['tensors']))
