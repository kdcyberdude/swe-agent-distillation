"""The original full actual-input FP64 native backward screen for the key32 primal."""
from pathlib import Path

import small_sft62_headsplit_vjp_probe as parent
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    text = replace_exact(Path(parent.__file__).read_text(), [
        ('import small_sft62_headsplit_attention as candidate',
         'import small_sft62_headsplit_n32_attention as candidate')])
    exec(compile(text,__file__+':FP64','exec'),globals())
