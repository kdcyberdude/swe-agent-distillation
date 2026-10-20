"""One storage-only offline gate after mixed-query register spill evidence."""
from pathlib import Path

import small_sft62_headsplit_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(Path(original.__file__).read_text(), [
        ('import small_sft62_headsplit_forward as candidate',
         'import small_sft62_headsplit_shared as candidate'),
        ('Q128features/registers plus128/shared', 'all Q512features in64KiB shared storage')])
    exec(compile(source,__file__+':CPU','exec'),globals())
