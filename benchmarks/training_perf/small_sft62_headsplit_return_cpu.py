"""Reuse unchanged partition tests; offline-compile the explicit shared branch."""
from pathlib import Path

import small_sft62_headsplit_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(Path(original.__file__).read_text(), [
        ('import small_sft62_headsplit_forward as candidate',
         'import small_sft62_headsplit_return as candidate')])
    exec(compile(source,__file__+':CPU','exec'),globals())
