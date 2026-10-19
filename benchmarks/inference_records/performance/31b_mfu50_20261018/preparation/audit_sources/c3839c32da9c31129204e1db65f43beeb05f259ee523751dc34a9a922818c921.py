"""Native unpadded BF16 KV content accounting; not an admission/fit claim."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from prepare_partition import ROOT,HERE,sha,save


def evaluate():
    import inspect
    from types import SimpleNamespace
    import torch
    from transformers import AutoConfig
    from vllm.config import VllmConfig
    from vllm.transformers_utils.configs.gemma4 import gemma4_layer_config
    from vllm.v1.kv_cache_interface import FullAttentionSpec,SlidingWindowSpec
    model=Path('/model');assert sha(model/'config.json')=='b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'
    config=AutoConfig.from_pretrained(model,local_files_only=True,trust_remote_code=False).text_config
    assert config.num_hidden_layers==60 and config.sliding_window==1024 and config.num_kv_shared_layers==0
    nominal=SimpleNamespace(max_concurrent_batches=7,scheduler_config=SimpleNamespace(max_num_batched_tokens=2048))
    native_bound=VllmConfig.max_in_flight_tokens.fget(nominal);assert native_bound==14336
    spec=json.loads((HERE/'prefill_single_history_spec_v1.json').read_text());partition=spec['pp_layer_partition']
    assert partition==[12,12,8,9,7,12]
    layers=[]
    for i,kind in enumerate(config.layer_types):
        layer=gemma4_layer_config(config,i)
        kwargs=dict(block_size=16,num_kv_heads=layer.num_key_value_heads,head_size=layer.head_dim,dtype=torch.bfloat16)
        if kind=='full_attention':
            cache=FullAttentionSpec(**kwargs);steady=cache.page_size_bytes*(32768//16);cap=steady
        else:
            assert kind=='sliding_attention'
            cache=SlidingWindowSpec(**kwargs,sliding_window=1024)
            steady=cache.page_size_bytes*cache.max_admission_blocks_per_request(max_in_flight_tokens=1,max_model_len=32768)
            cap=cache.page_size_bytes*cache.max_admission_blocks_per_request(max_in_flight_tokens=native_bound,max_model_len=32768)
        assert cache.page_size_bytes==cache.unpadded_page_size_bytes
        layers.append(dict(layer=i,kind=kind,kv_heads=layer.num_key_value_heads,head_dim=layer.head_dim,
            native_page_bytes=cache.page_size_bytes,steady_content_bytes=steady,per_request_admission_cap_content_bytes=cap))
    ranks=[];start=0
    for rank,count in enumerate(partition):
        selected=layers[start:start+count];steady=sum(r['steady_content_bytes'] for r in selected)
        ranks.append(dict(rank=rank,start_layer=start,end_layer=start+count,
            full_layers=sum(r['kind']=='full_attention' for r in selected),local_layers=sum(r['kind']=='sliding_attention' for r in selected),
            one_full32K_request_steady_content_GiB=steady/2**30,
            logical_steady_content_GiB_by_concurrent_full32K_requests={str(n):n*steady/2**30 for n in (6,12,24,36)},
            one_request_native_worst_admission_cap_content_GiB=sum(r['per_request_admission_cap_content_bytes'] for r in selected)/2**30))
        start+=count
    base=Path('/usr/local/lib/python3.12/dist-packages/vllm')
    sources=[base/p for p in ('model_executor/models/gemma4.py','transformers_utils/configs/gemma4.py','v1/kv_cache_interface.py')]
    return dict(CPU_only=True,GPU_devices=0,model_startups=0,weights_read=False,block_size_assumption=16,
        target_context_tokens=32768,KV_dtype='BF16',configured_global_max_in_flight_tokens=native_bound,
        scheduler_guard_actual_global_token_upper_bound=7*1024,
        max_in_flight_property_source=inspect.getsource(VllmConfig.max_in_flight_tokens.fget),
        per_rank=ranks,per_layer=layers,hardware_capacity_qualified=False,higher_concurrency_admitted=False,
        K_equals_V_config_does_not_prove_cache_alias=True,
        scope='CPU native unpadded content only, separate K/V. Full32K context and native sliding admission with1 in-flight token plus alignment. Logical payloads exclude weights, allocator grouping/padding, graph/workspace, deferred frees and shared in-flight storage. The per-request worst cap uses the global14336-token bound; multiplying that cap by concurrent requests double-counts a shared budget and is not a joint memory requirement. Physical runtime KV specs/pool and no-preemption fit are still required before increasing concurrency. No KV precision/layout/default change.',
        source_sha256={str(p):sha(p) for p in sources})


def main():
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=128m',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '-e','XDG_CACHE_HOME=/tmp/cache','-e','HF_HUB_OFFLINE=1','-e','PYTHONPATH='+str(HERE)+':'+str(ROOT/'benchmarks/training_perf'),
        '--mount','type=bind,src='+str(ROOT)+',dst='+str(ROOT)+',readonly',
        '--mount','type=bind,src='+str(ROOT/'models/gemma-4-31b-it-qat-w4a16-ct')+',dst=/model,readonly',
        '--entrypoint','/usr/bin/python3','sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
        '-B',str(source),'--inside']
    result=subprocess.run(command,capture_output=True,text=True,timeout=45)
    save(HERE/'KV_capacity_installed_CPU_v1.json',dict(returncode=result.returncode,command=command,
        stdout=result.stdout,stderr=result.stderr,source_sha256=sha(source)))
    assert result.returncode==0,result.stderr
    report=json.loads(result.stdout.strip().splitlines()[-1]);save(HERE/'KV_capacity_content_accounting_v1.json',report)
    print(json.dumps({k:report[k] for k in ('CPU_only','configured_global_max_in_flight_tokens','per_rank','hardware_capacity_qualified')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:print(json.dumps(evaluate()))
    else:main()
