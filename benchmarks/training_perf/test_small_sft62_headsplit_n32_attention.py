"""Reuse the primal/VJP seam regression with the concrete key32 module selected."""
from pathlib import Path

import test_small_sft62_headsplit_attention as parent
from small_sft62_sustained_worker import replace_exact

text = Path(parent.__file__).read_text()
for before,after in [
    ('import small_sft62_headsplit_attention as candidate','import small_sft62_headsplit_n32_attention as candidate'),
    ('import small_sft62_headsplit_binding as binding','import small_sft62_headsplit_n32_binding as binding'),
    ('import small_sft62_headsplit_model as model','import small_sft62_headsplit_n32_model as model'),
    ('import small_sft62_headsplit_bracket as bracket','import small_sft62_headsplit_n32_bracket as bracket'),
    ("'../small_sft62_headsplit_binding.py'","'../small_sft62_headsplit_n32_binding.py'")]:
    text = replace_exact(text,[(before,after)])
exec(compile(text,__file__+':tests','exec'),globals())
