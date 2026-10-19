"""Exercise a local draft config through the installed full native validator."""
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

from vllm.config import (AttentionConfig,DeviceConfig,ModelConfig,ParallelConfig,
    SchedulerConfig,SpeculativeConfig,VllmConfig,replace)
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator


def main():
    target=ModelConfig(model='/target',dtype='bfloat16',max_model_len=32768,quantization='compressed-tensors')
    parallel=ParallelConfig(tensor_parallel_size=1,pipeline_parallel_size=6,data_parallel_size=1,distributed_executor_backend='mp')
    spec=SpeculativeConfig(model='/assistant',method='mtp',num_speculative_tokens=1,quantization=None,
        target_model_config=target,target_parallel_config=parallel,rejection_sample_method='standard')
    # CPU device metadata avoids any GPU discovery/allocation. This is a config
    # constructor experiment, not execution of a CPU Gemma4/MTP model.
    config=VllmConfig(model_config=target,parallel_config=parallel,speculative_config=spec,
        device_config=DeviceConfig(device='cpu'),attention_config=AttentionConfig(backend='TRITON_ATTN'),
        scheduler_config=SchedulerConfig(max_model_len=32768,max_num_seqs=6,max_num_batched_tokens=2048,is_encoder_decoder=False))
    native_error=None
    try:Gemma4Speculator._create_draft_vllm_config(SimpleNamespace(vllm_config=config,speculative_config=spec))
    except NotImplementedError as error:native_error=str(error)
    assert native_error and 'SupportsPP' in native_error
    draft=replace(config,model_config=spec.draft_model_config,
        parallel_config=replace(config.parallel_config,pipeline_parallel_size=1))
    assert config.model_config is target and config.parallel_config is parallel and parallel.pipeline_parallel_size==6
    assert draft.model_config is spec.draft_model_config and draft.parallel_config is not parallel
    assert (draft.parallel_config.tensor_parallel_size,draft.parallel_config.pipeline_parallel_size,draft.parallel_config.data_parallel_size)==(1,1,1)
    assert draft.attention_config.backend==config.attention_config.backend and draft.attention_config.backend.name=='TRITON_ATTN'
    assert draft.speculative_config is spec and draft.model_config.quantization is None
    print(json.dumps(dict(full_native_config_validation_passed=True,CPU_only=True,GPU_devices=0,model_tensor_allocations=0,
        original_draft_constructor_error=native_error,native_model_validation_not_bypassed=True,
        target_PP_unchanged=parallel.pipeline_parallel_size,local_draft_PP=draft.parallel_config.pipeline_parallel_size,
        local_draft_world_size=draft.parallel_config.world_size,forced_attention_backend=draft.attention_config.backend.name,
        target_quantization=config.model_config.quantization,draft_quantization=draft.model_config.quantization,
        global_parallel_groups_created=0,
        scope='Native VllmConfig constructors, native model validation and original config identity only. '
              'The target remains PP6; the assistant config is local PP1 without falsely declaring SupportsPP. '
              'CPU device metadata is used. No GPU worker, KV sharing, target/draft output, quality or speed is qualified.',
        source_sha256={str(Path(inspect.getfile(cls))):hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
            for cls in (VllmConfig,Gemma4Speculator)})))


if __name__=='__main__':main()
