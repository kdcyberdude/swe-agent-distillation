"""Evaluate native in-flight KV reservations without allocating model/GPU tensors."""
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess

from prepare_partition import HERE,sha,save


def check():
    spec=json.loads((HERE/'singleton_fit_spec_v1.json').read_text());file=Path(spec['model'])/'model.safetensors'
    with file.open('rb') as stream:length=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(length))
    groups=Counter()
    for key,value in header.items():
        if key!='__metadata__':groups['.'.join(key.split('.')[:2])]+=value['data_offsets'][1]-value['data_offsets'][0]
    code=r'''import hashlib,inspect,json,torch
import vllm.platforms as platforms
from vllm.platforms.cpu import CpuPlatform
platforms._current_platform=CpuPlatform()
from types import SimpleNamespace as S
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import FullAttentionSpec,SlidingWindowSpec
rows=[]
for cap in (1024,2048):
    config=S(model_config=S(max_model_len=32768),parallel_config=S(decode_context_parallel_size=1),max_concurrent_batches=2,scheduler_config=S(max_num_batched_tokens=cap))
    config.max_in_flight_tokens=VllmConfig.max_in_flight_tokens.fget(config)
    full=FullAttentionSpec(block_size=16,num_kv_heads=4,head_size=512,dtype=torch.bfloat16)
    local=SlidingWindowSpec(block_size=16,num_kv_heads=16,head_size=256,dtype=torch.bfloat16,sliding_window=1024)
    full_bytes=full.max_memory_usage_bytes(config);local_bytes=local.max_memory_usage_bytes(config)
    rows.append(dict(chunk_capacity=cap,concurrent_batches=2,max_in_flight_tokens=config.max_in_flight_tokens,full_layer_bytes=full_bytes,sliding_layer_bytes=local_bytes,native_unpadded60layer_maximum_bytes=10*full_bytes+50*local_bytes))
paths={inspect.getsourcefile(cls) for cls in (VllmConfig,SlidingWindowSpec)}
print(json.dumps(dict(CPU_only=True,GPU_devices=0,model_startups=0,rows=rows,source_sha256={p:hashlib.sha256(open(p,'rb').read()).hexdigest() for p in paths},native_max_in_flight_source=inspect.getsource(VllmConfig.max_in_flight_tokens.fget),native_sliding_admission_source=inspect.getsource(SlidingWindowSpec.max_admission_blocks_per_request))))
'''
    command=['docker','run','--rm','--read-only','--tmpfs','/tmp:rw,size=128m','--network','none','--cpus','1','--memory','2g','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1',
        '--entrypoint','/usr/bin/python3',spec['image'],'-c',code]
    run=subprocess.run(command,capture_output=True,text=True,timeout=45);assert run.returncode==0,run.stderr;native=json.loads(run.stdout.strip().splitlines()[-1])
    result=dict(CPU_only=True,model_startups=0,GPU_devices=0,native=native,checkpoint_prefix_bytes=dict(groups),
        original_plan_status='The3.28125GiB calculation in the first header plan is steady-state logical K/V for local windows and full32K attention. It is not a conservative native startup/cache-pool requirement: native sliding reservations also include in-flight chunks and block rounding. Keep the original receipt unchanged; this refines its limitation.',
        checkpoint_caution='Full checkpoint bytes also include separate lm_head and vision tensors. The retained native constructor ties the head and the declared language-model-only CLI excludes vision. Actual loaded alias/weights/allocation must be observed on GPU; this header grouping does not prove runtime memory.',
        native_cache_caution='Native specs evaluated with block_size16, K/V separate, actual head counts and two async batches. Reported sum omits physical group/page padding, other block-size/backend choices, allocator, repacking, CUDA/graphs and activations. It is a conditional minimum before those costs, not a replacement for actual memory admission.',
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    save(HERE/'singleton_native_KV_accounting_CPU_v1.json',result);print(json.dumps(dict(prefix_GiB={k:v/2**30 for k,v in groups.items()},native_KV=[dict(chunk=r['chunk_capacity'],KV_GiB=r['native_unpadded60layer_maximum_bytes']/2**30) for r in native['rows']])))


if __name__=='__main__':check()
