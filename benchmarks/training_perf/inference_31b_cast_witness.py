"""Read the native global cast policy alongside the loaded singleton metadata."""
from inference_31b_singleton_witness import SingletonWitness


class CastWitness(SingletonWitness):
    def gemma31b_singleton_witness(self):
        from torch._inductor import config
        row = SingletonWitness.gemma31b_singleton_witness(self)
        row['compiler_policy']['emulate_precision_casts'] = config.emulate_precision_casts
        return row
