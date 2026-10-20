"""Original full observer with native checks and sampled diagnostic SHA256."""
from pathlib import Path

import small_sft62_gradient_batch_observed_worker as original
from small_sft62_sustained_worker import replace_exact

text=replace_exact(Path(original.__file__).read_text(),[
    ('import small_sft62_gradient_batch as gradient_batch',
     'import small_sft62_gradient_sampling as gradient_batch')])
exec(compile(text,__file__+':observer','exec'),globals())
