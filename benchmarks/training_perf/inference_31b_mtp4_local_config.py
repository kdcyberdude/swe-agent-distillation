"""Dedicated four-draft local assistant config; keep the one-draft helper intact."""


def local_four_draft_config(target, replace):
    parallel, spec = target.parallel_config, target.speculative_config
    if ((parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size) != (1, 6, 1)
            or target.model_config.quantization != 'compressed-tensors' or str(target.model_config.dtype) != 'torch.bfloat16'
            or target.attention_config.backend.name != 'TRITON_ATTN' or spec.method != 'mtp'
            or spec.num_speculative_tokens != 4 or spec.rejection_sample_method != 'standard'
            or spec.draft_model_config.quantization is not None or str(spec.draft_model_config.dtype) != 'torch.bfloat16'):
        raise ValueError('Require original TP1PP6DP1 QAT/BF16 and four-draft standard MTP')
    model = target.model_config
    draft = replace(target, model_config=spec.draft_model_config,
                    parallel_config=replace(parallel, pipeline_parallel_size=1))
    if (target.parallel_config is not parallel or parallel.pipeline_parallel_size != 6 or target.model_config is not model
            or draft.parallel_config is parallel or draft.parallel_config.pipeline_parallel_size != 1
            or draft.parallel_config.tensor_parallel_size != 1 or draft.parallel_config.data_parallel_size != 1
            or draft.model_config is not spec.draft_model_config or draft.attention_config.backend != target.attention_config.backend):
        raise ValueError('Local draft config changed the target or native forced attention backend')
    return draft
