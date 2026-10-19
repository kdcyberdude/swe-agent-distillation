"""Read-only actual no-speculation/native runner witness for fresh controls."""
from inference_31b_cast_policy_witness import CastPolicyWitness


class NativeHistoryWorker(CastPolicyWitness):
    def gemma31b_history_witness(self):
        scheduler=self.vllm_config.scheduler_config.scheduler_cls
        if not isinstance(scheduler,str):scheduler=scheduler.__module__+'.'+scheduler.__name__
        return dict(rank=self.rank,runner_module=type(self.model_runner).__module__,
            speculative_config_present=self.vllm_config.speculative_config is not None,
            speculator=type(self.model_runner.speculator).__name__ if self.model_runner.speculator is not None else None,
            scheduler_class=scheduler,
            engine_token_capacity=self.vllm_config.scheduler_config.max_num_batched_tokens,
            pipeline_batches=self.vllm_config.max_concurrent_batches)
