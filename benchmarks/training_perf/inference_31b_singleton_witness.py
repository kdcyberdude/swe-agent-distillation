"""Read the complete singleton model placement, precision and memory metadata."""
import os


def loaded_model(root):
    models=[m for m in root.modules() if type(m).__name__=='Gemma4Model']
    causal=[m for m in root.modules() if type(m).__name__=='Gemma4ForCausalLM']
    if len(models)!=1 or len(causal)!=1 or causal[0].model is not models[0]:raise ValueError('Expected one native language model inside the serving wrapper')
    return models[0],causal[0].lm_head.weight is models[0].embed_tokens.weight


class SingletonWitness:
    def gemma31b_singleton_witness(self):
        import torch
        from torch._inductor import config
        from vllm import envs
        from inference_adk_qat_attention_probe import validate_device_identity
        parallel=self.vllm_config.parallel_config
        if (parallel.tensor_parallel_size,parallel.pipeline_parallel_size,parallel.data_parallel_size)!=(1,1,1):raise ValueError('Expected native TP1/PP1/DP1')
        if torch.cuda.device_count()!=1:raise ValueError('Expected exactly the leased singleton device')
        expected=os.environ['GEMMA31B_EXPECTED_UUID'];validate_device_identity(torch.cuda.get_device_properties(0),expected)
        model,tied=loaded_model(self.model_runner.get_model());layers=[i for i,layer in enumerate(model.layers) if type(layer).__name__!='PPMissingLayer']
        free,total=torch.cuda.mem_get_info();scheduler=self.vllm_config.scheduler_config
        return dict(worker_rank=self.rank,GPU_UUID=expected,parallel=[1,1,1],start_layer=model.start_layer,end_layer=model.end_layer,
            actual_layer_indices=layers,full_attention_indices=[i for i in layers if model.config.layer_types[i]=='full_attention'],
            model_dtype=str(self.vllm_config.model_config.dtype),KV_dtype=self.vllm_config.cache_config.cache_dtype,
            max_model_len=self.vllm_config.model_config.max_model_len,max_num_seqs=scheduler.max_num_seqs,max_num_batched_tokens=scheduler.max_num_batched_tokens,
            gpu_memory_utilization=self.vllm_config.cache_config.gpu_memory_utilization,
            use_v2_model_runner=self.vllm_config.use_v2_model_runner,async_scheduling=scheduler.async_scheduling,max_concurrent_batches=self.vllm_config.max_concurrent_batches,
            tied_head_embedding_weight=tied,
            compiler_policy=dict(deterministic=config.deterministic,batch_invariant=config.batch_invariant,vllm_batch_invariant=envs.VLLM_BATCH_INVARIANT),
            memory=dict(free_bytes=free,total_bytes=total,allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated()),
            scope='Read-only actual loaded metadata and allocator statistics; no tensor invocation or mutation.')
