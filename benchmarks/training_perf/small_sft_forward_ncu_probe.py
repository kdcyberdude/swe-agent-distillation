"""One NVTX-selected original full32K BF16/F32 forward, with warm-byte checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal

import small_sft_forward_resources as current


def measured(torch,query,key,value):
    native = current.native()
    expected,lse_expected = native.forward(torch,query,key,value,tile=64,columns=64,warps=8)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range('small_sft_global_forward'):
        actual,lse = native.forward(torch,query,key,value,tile=64,columns=64,warps=8)
    torch.cuda.synchronize()
    assert torch.equal(actual.contiguous().view(torch.uint8),expected.contiguous().view(torch.uint8))
    assert torch.equal(lse.contiguous().view(torch.uint8),lse_expected.contiguous().view(torch.uint8))
    return actual,lse


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert len(visible) == 1 and visible[0].startswith('GPU-')
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('90s NCU probe bound')))
    signal.alarm(90)
    metadata = json.loads((args.capture/'metadata.json').read_text())
    operands = args.capture/'operands.safetensors'
    digest = hashlib.sha256(operands.read_bytes()).hexdigest()
    assert digest == metadata['sha256'] and metadata['scale'] == 1. and metadata['dropout'] == 0.
    assert metadata['is_causal'] and metadata['mask_is_none']
    import torch
    from safetensors.torch import load_file,save_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cpu = load_file(str(operands))
    q,k,v = [cpu[name].to('cuda').transpose(1,2).contiguous() for name in ('query','key','value')]
    k,v = [t.expand_as(q) for t in (k,v)]
    y,lse = measured(torch,q,k,v)
    assert bool(torch.isfinite(y).all() & torch.isfinite(lse).all())
    allocator = torch.cuda.memory_stats()
    assert allocator['num_alloc_retries'] == allocator['num_ooms'] == 0
    assert allocator['reserved_bytes.all.peak'] <= 12*2**30
    args.output.mkdir(parents=True,exist_ok=False)
    save_file(dict(Y=y.cpu(),LSE=lse.cpu()),str(args.output/'outputs.safetensors'))
    report = dict(passed=True,GPU_UUID=visible[0],capability=list(torch.cuda.get_device_capability()),
        source_sha256=hashlib.sha256(current.native().SOURCE.encode()).hexdigest(),
        capture_sha256=digest,input_strides={name:list(t.stride()) for name,t in [('query',q),('key',k),('value',v)]},
        native_byte_exact=dict(Y=True,LSE=True),allocator=allocator,
        scope='One original M64/N64/R64/8warp BF16/F32 primal selected by NVTX after one warm call; no kernel/precision/schedule change. NCU replay/cache effects are diagnostic, not model timing or MFU.')
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
