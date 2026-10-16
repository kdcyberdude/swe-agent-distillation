"""Same full32K FP32 attention gates with independent-head launch batching."""
from pathlib import Path
source=Path(__file__).with_name('small_sft_util50_workspace_probe.py').read_text()
seams=[
    ("HERE / 'small_sft_util50_score_workspace.py'","HERE / 'small_sft_util50_head_workspace.py'"),
    ('for tile in ((2 if torch.cuda.get_device_capability()[0]==8 else 4),):',
     'for tile in ((2,4,8)if torch.cuda.get_device_capability()[0]==8 else(1,2,4)):'),
    ('flex.create(torch, tile=tile, enabled=True)',
     'flex.create(torch, tile=2 if torch.cuda.get_device_capability()[0]==8 else 4, enabled=True, heads=tile)'),
]
for before,after in seams:
    assert source.count(before)==1
    source=source.replace(before,after,1)
exec(compile(source,__file__+':heads','exec'))
