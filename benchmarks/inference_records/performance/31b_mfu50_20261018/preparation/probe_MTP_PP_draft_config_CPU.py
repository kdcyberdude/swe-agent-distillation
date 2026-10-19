"""Reproduce assistant PP validation with installed native config classes, CPU only."""
import hashlib
import inspect
import json
from pathlib import Path

import torch
from vllm.config import ModelConfig,ParallelConfig,SpeculativeConfig


def main():
    target=ModelConfig(model='/target',dtype='bfloat16',max_model_len=32768,quantization='compressed-tensors')
    parallel=ParallelConfig(tensor_parallel_size=1,pipeline_parallel_size=6,data_parallel_size=1,distributed_executor_backend='mp')
    spec=SpeculativeConfig(model='/assistant',method='mtp',num_speculative_tokens=1,quantization=None,
        target_model_config=target,target_parallel_config=parallel,rejection_sample_method='standard')
    draft=spec.draft_model_config
    outcomes={}
    for count in (6,1):
        candidate=ParallelConfig(tensor_parallel_size=1,pipeline_parallel_size=count,data_parallel_size=1,distributed_executor_backend='mp')
        try:
            draft.verify_with_parallel_config(candidate);outcomes[str(count)]=dict(passed=True)
        except Exception as error:outcomes[str(count)]=dict(passed=False,type=type(error).__name__,message=str(error))
    assert not outcomes['6']['passed'] and outcomes['6']['type']=='NotImplementedError' and outcomes['1']['passed']
    assert parallel.pipeline_parallel_size==6 and target.quantization=='compressed-tensors' and target.dtype==torch.bfloat16
    result=dict(reproduced=True,CPU_only=True,GPU_devices=0,model_tensor_allocations=0,
        native_model_validation_not_bypassed=True,target_pipeline_parallel_size=parallel.pipeline_parallel_size,
        draft_model_type=draft.hf_config.model_type,draft_architectures=draft.architectures,
        draft_dtype=str(draft.dtype),draft_quantization=draft.quantization,outcomes=outcomes,
        scope='Actual metadata/config/registry validation only. PP1 draft metadata can pass the native interface check. '
              'No target parallel group/config is changed, no draft model is instantiated and no PP6 execution/KV-sharing '
              'or embedding/numerical/quality/performance claim follows.',
        installed_sources={str(Path(inspect.getfile(cls))):hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
            for cls in (ModelConfig,ParallelConfig,SpeculativeConfig)})
    print(json.dumps(result))


if __name__=='__main__':main()
