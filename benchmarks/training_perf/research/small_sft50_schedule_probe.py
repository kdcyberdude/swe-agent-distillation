"""Full32K original FP32 gates; joint head/query-prefix scheduling before training."""
from pathlib import Path
source=Path(__file__).with_name('small_sft30_flex_probe.py').read_text()
source=source.replace("HERE / 'small_sft30_flex.py'","HERE / 'small_sft50_schedule_attention.py'").replace('for tile in (32, 64, 16):','for tile in (64,32,16,8,4):')
exec(compile(source,__file__,'exec'))
