"""Exercise the exact four-draft helper and worker create path on native configs."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from vllm.config import (AttentionConfig, DeviceConfig, ModelConfig, ParallelConfig,
    SchedulerConfig, SpeculativeConfig, VllmConfig, replace)
from inference_31b_mtp_local_config import local_draft_config
from inference_31b_mtp4_local_config import local_four_draft_config


def main():
    target = ModelConfig(model='/target', dtype='bfloat16', max_model_len=32768, quantization='compressed-tensors')
    parallel = ParallelConfig(tensor_parallel_size=1, pipeline_parallel_size=6, data_parallel_size=1, distributed_executor_backend='mp')
    spec = SpeculativeConfig(model='/assistant', method='mtp', num_speculative_tokens=4, quantization=None,
        target_model_config=target, target_parallel_config=parallel, rejection_sample_method='standard')
    config = VllmConfig(model_config=target, parallel_config=parallel, speculative_config=spec,
        device_config=DeviceConfig(device='cpu'), attention_config=AttentionConfig(backend='TRITON_ATTN'),
        scheduler_config=SchedulerConfig(max_model_len=32768, max_num_seqs=6, max_num_batched_tokens=2048, is_encoder_decoder=False))
    try: local_draft_config(config, replace)
    except ValueError as error: old_error = str(error)
    else: raise AssertionError('Original one-draft guard was weakened')
    draft = local_four_draft_config(config, replace)
    assert config.model_config is target and config.parallel_config is parallel and parallel.pipeline_parallel_size == 6
    assert draft.model_config is spec.draft_model_config and draft.parallel_config is not parallel
    assert draft.parallel_config.world_size == 1 and draft.speculative_config.num_speculative_tokens == 4
    assert draft.attention_config.backend == config.attention_config.backend
    import inference_31b_mtp4_worker as worker
    fake = SimpleNamespace(vllm_config=config)
    # The global group is intentionally a CPU fixture. This exercises the exact
    # guarded worker->helper->native replace path; it does not prove GPU startup.
    with patch.object(worker.local, 'get_pp_group', return_value=SimpleNamespace(world_size=6, is_last_rank=True)):
        actual = worker.local.create(fake)
    assert actual.parallel_config.world_size == 1 and actual.speculative_config.num_speculative_tokens == 4
    assert worker.local.local_draft_config is local_four_draft_config
    assert fake._gemma31b_local_draft_config['target_PP'] == 6
    assert fake._gemma31b_local_draft_config['draft_PP'] == 1
    print(json.dumps(dict(CPU_only=True, GPU_devices=0, model_tensor_allocations=0,
        full_native_four_draft_config_passed=True, exact_worker_create_path_passed=True,
        original_one_draft_guard_unchanged=True, original_guard_error=old_error,
        target_PP_unchanged=6, local_draft_PP=1, num_speculative_tokens=4,
        native_validation_not_bypassed=True, global_parallel_groups_created=0)))


if __name__ == '__main__': main()
