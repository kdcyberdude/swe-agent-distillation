"""Tiny CUDA activity and graph replay, continuing after the capture ends."""
import json
from pathlib import Path
import time
import torch

torch.set_num_threads(1)
assert torch.cuda.device_count() == 1
x = torch.ones((1024, 1024), device='cuda', dtype=torch.bfloat16)
y = torch.empty_like(x)
for _ in range(8):
    torch.mm(x, x, out=y)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    torch.mm(x, x, out=y)
time.sleep(.5)
start = time.monotonic()
torch.cuda.profiler.start()
while time.monotonic()-start < 3:
    for _ in range(32):
        graph.replay()
    torch.cuda.synchronize()
torch.cuda.profiler.stop()
assert torch.isfinite(y).all().item()
Path('/kaggle/working/target_receipt.json').write_text(json.dumps(dict(
    begin=start, end=time.monotonic(), device=torch.cuda.get_device_name(),
    maximum_allocated=torch.cuda.max_memory_allocated(), expected=1024, actual=y[0, 0].item()))+'\n')
