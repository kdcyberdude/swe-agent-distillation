"""Full-work BF16/F32 resource gate for the sixteen-warp attention tile."""
from pathlib import Path

import small_sft62_headsplit_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(Path(original.__file__).read_text(), [
        ('import small_sft62_headsplit_forward as candidate',
         'import small_sft62_headsplit_w16 as candidate'),
        ('options=dict(num_warps=8,', 'options=dict(num_warps=16,'),
        ('len(sites) != 256', 'len(sites) != 128'),
        ('Exactly full256 BF16/F32 MMA sites per64-key tile required',
         'Exactly128 BF16/F32 MMA sites across16warps: full original256sites/8warps work required'),
        ('One G2/M64/N64 D512 full primal', 'One16warp G2/M64/N64 D512 full primal')])
    exec(compile(source,__file__+':CPU','exec'),globals())
