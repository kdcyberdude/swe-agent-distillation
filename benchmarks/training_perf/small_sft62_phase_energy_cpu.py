"""CPU exact source/real-update-energy/null-phase/inline-validation ownership proofs."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_phase_energy.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU3 exactsourceinverse/only4optionalphasequeriesremoved; every native GPUop/norm/hash/clip/Adam inline; actual whole-update BoardEnergy delta unchanged andunmeasuredphaseexplicitnull; fullmain/recipe/bracket ownership compiled. No CUDA/model600 claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
