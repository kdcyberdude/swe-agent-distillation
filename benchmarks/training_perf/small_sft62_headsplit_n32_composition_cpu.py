"""Three focused CPU composition checks for the concrete key32 successor."""
from pathlib import Path

import small_sft62_headsplit_composition_cpu as parent
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    text = replace_exact(Path(parent.__file__).read_text(), [
        ('test_small_sft62_headsplit_attention.py','test_small_sft62_headsplit_n32_attention.py')])
    exec(compile(text,__file__+':CPU','exec'),globals())
