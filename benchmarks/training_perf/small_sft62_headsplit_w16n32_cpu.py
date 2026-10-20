"""Offline full-work register/shared-capacity gate for the32-key alternative."""
from pathlib import Path

import small_sft62_headsplit_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(Path(original.__file__).read_text(), [
        ('import small_sft62_headsplit_forward as candidate',
         'import small_sft62_headsplit_w16n32 as candidate'),
        ('options=dict(num_warps=8,','options=dict(num_warps=16,'),
        ('len(sites) != 256','len(sites) != 64'),
        ('Exactly full256 BF16/F32 MMA sites per64-key tile required',
         'Exactly64 BF16/F32 sites*16warps*two32keytiles: original256sites*8warps per64keys required'),
        ("proof['registers'] <= 255","proof['registers'] <= 128"),
        ('One G2/M64/N64 D512 full primal, D256 warp groups, Q128features/registers plus128/shared',
         'One16warp G2/M64/N32 D512 full primal, D256 warp groups, full64KiB shared Q;128register/thread limit')])
    exec(compile(source,__file__+':CPU','exec'),globals())
