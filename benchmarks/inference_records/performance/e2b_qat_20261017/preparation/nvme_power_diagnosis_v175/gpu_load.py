"""One visible GPU, under 1 GiB tensors, five-second pulse, no model or files."""
import json
import os
import subprocess
import time
import torch

torch.set_num_threads(1)
assert torch.cuda.device_count() == 1
reader = None
if os.environ.get('DIAG_READ_NVME') == '1':
    reader = subprocess.Popen(['/usr/bin/timeout', '-k', '1', '12', '/bin/dd',
        'if=/dev/nvme0n1', 'of=/dev/null', 'bs=4M', 'count=131072',
        'iflag=direct', 'status=none'])
    print(json.dumps({'event': 'ssd_read_start', 'unix': time.time()}), flush=True)
    time.sleep(2)
a = torch.ones((8192, 8192), device='cuda', dtype=torch.bfloat16)
b = torch.ones_like(a)
c = torch.empty_like(a)
torch.cuda.synchronize()
print(json.dumps({'event': 'compute_start', 'unix': time.time(),
    'device': torch.cuda.get_device_name(), 'tensor_bytes': 3 * a.numel() * a.element_size()}), flush=True)
start = time.monotonic()
iterations = 0
while time.monotonic() - start < 5:
    torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    iterations += 1
assert c[0, 0].item() == 8192
print(json.dumps({'event': 'compute_end', 'unix': time.time(), 'iterations': iterations,
    'peak_cuda_bytes': torch.cuda.max_memory_allocated()}), flush=True)
if reader is not None:
    reader.terminate()
    reader.wait(timeout=2)
