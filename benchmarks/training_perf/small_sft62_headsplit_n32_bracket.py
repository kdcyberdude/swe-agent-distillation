"""The unchanged complete native/candidate/native bracket for the key32 provider."""
from pathlib import Path

import small_sft62_headsplit_bracket as parent
from small_sft62_sustained_worker import replace_exact

text = replace_exact(Path(parent.__file__).read_text(), [
    ('small_sft62_headsplit_model.py','small_sft62_headsplit_n32_model.py')])
exec(compile(text,__file__+':bracket','exec'),globals())
