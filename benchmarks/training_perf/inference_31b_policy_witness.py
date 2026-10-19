"""Read loaded layer placement and the actual native compiler policy per worker."""
import os

from inference_31b_partition_witness import PartitionWitness


class PolicyWitness:
    def gemma31b_partition_witness(self):
        import torch
        from torch._inductor import config
        from vllm import envs
        row=PartitionWitness.gemma31b_partition_witness(self)
        row['compiler_policy']=dict(deterministic=config.deterministic,batch_invariant=config.batch_invariant,
            effective_deterministic=bool(config.deterministic or config.batch_invariant),global_deterministic=torch.are_deterministic_algorithms_enabled(),
            deterministic_env=os.environ.get('TORCHINDUCTOR_DETERMINISTIC'),batch_invariant_env=os.environ.get('TORCHINDUCTOR_BATCH_INVARIANT'),
            vllm_batch_invariant=envs.VLLM_BATCH_INVARIANT,vllm_batch_invariant_env=os.environ.get('VLLM_BATCH_INVARIANT'),
            model_dtype=str(self.vllm_config.model_config.dtype))
        return row
