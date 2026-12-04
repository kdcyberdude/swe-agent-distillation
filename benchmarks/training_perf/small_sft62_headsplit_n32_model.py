"""Keep the complete all-RMS/R12288 recipe; select only the key32 primal binding."""
from pathlib import Path

import small_sft62_headsplit_model as parent
from small_sft62_sustained_worker import replace_exact

text = replace_exact(Path(parent.__file__).read_text(), [
    ("'../small_sft62_headsplit_binding.py'","'../small_sft62_headsplit_n32_binding.py'")])
exec(compile(text,__file__+':model','exec'),globals())
