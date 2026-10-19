"""Read native cast preservation and placement on each pipeline worker."""
import os

from inference_31b_policy_witness import PolicyWitness


class CastPolicyWitness:
    def gemma31b_partition_witness(self):
        from torch._inductor import config
        row = PolicyWitness.gemma31b_partition_witness(self)
        row['compiler_policy'].update(emulate_precision_casts=config.emulate_precision_casts,
                                      emulate_precision_casts_env=os.environ.get('TORCHINDUCTOR_EMULATE_PRECISION_CASTS'))
        return row
