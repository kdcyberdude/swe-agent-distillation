"""One visible GPU, under 1 GiB tensors, 25 seconds of compute, no model or files."""
import json
import time
import torch

torch.set_num_threads(1)
assert torch.cuda.device_count() == 1
a = torch.ones((8192, 8192), device='cuda', dtype=torch.bfloat16)
b = torch.ones_like(a)
c = torch.empty_like(a)
torch.cuda.synchronize()
print(json.dumps({'event': 'compute_start', 'unix': time.time(),
    'device': torch.cuda.get_device_name(), 'tensor_bytes': 3 * a.numel() * a.element_size()}), flush=True)
start = time.monotonic()
iterations = 0
while time.monotonic() - start < 25:
    torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    iterations += 1
assert c[0, 0].item() == 8192
print(json.dumps({'event': 'compute_end', 'unix': time.time(), 'iterations': iterations,
    'peak_cuda_bytes': torch.cuda.max_memory_allocated()}), flush=True)
