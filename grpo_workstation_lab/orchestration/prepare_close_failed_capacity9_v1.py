"""Preserve the new cat OOM and derive the unchanged exact-owner cleanup."""
from pathlib import Path
import subprocess

G = Path(__file__).resolve().parents[1]
source = (G / 'orchestration/close_failed_capacity7_v1.py').read_text().replace(
    'BACKWARD7', 'BACKWARD9').replace('29702', '29704').replace(
    "'_efficient_attention_backward' in row['error']",
    "'return torch.cat(pieces, dim=1)' in row['error'] and '1024.00 MiB' in row['error']").replace(
    'saved_actual_full32k_efficient_attention_backward_OOM', 'saved_actual_full32k_checkpoint_attention_cat_OOM').replace(
    "'at::native::_efficient_attention_backward'", "'checkpoint_recompute_attention_output_cat'").replace(
    '536870912', '1073741824').replace("'efficient_attention_backward'", "'checkpoint_attention_output_cat'").replace(
    'bound repeated Q heads to4 during backward only', 'stream unchanged attention tiles into one final output buffer')
target = G / 'orchestration/close_failed_capacity9_v1.py'
with target.open('x') as out:
    out.write(source)
subprocess.run(['/usr/bin/python3', str(target)], check=True)
