"""Header-only feasibility for a native31B singleton replica; no GPU admission."""
import json
from pathlib import Path
import sqlite3
import struct
import subprocess

from prepare_partition import HERE,sha,save


def plan():
    spec=json.loads((HERE/'decode_trace_spec_v1.json').read_text());model=Path(spec['overrides']['model_dir']);configuration=model/'config.json';config=json.loads(configuration.read_text());c=config['text_config']
    file=model/'model.safetensors'
    with file.open('rb') as stream:
        length=struct.unpack('<Q',stream.read(8))[0];assert length<8*1024**2;header=json.loads(stream.read(length))
    tensors={k:v for k,v in header.items() if k!='__metadata__'};represented=sum(v['data_offsets'][1]-v['data_offsets'][0] for v in tensors.values())
    assert c['num_kv_shared_layers']==0
    kv=0
    for kind in c['layer_types']:
        full=kind=='full_attention';heads=c['num_global_key_value_heads'] if full else c['num_key_value_heads'];dim=c['global_head_dim'] if full else c['head_dim']
        # Raw K=V projection sharing does not alias differently normalized/RoPE'd KV.
        kv+=min(32768,32768 if full else c['sliding_window'])*heads*dim*2*2
    trace=json.loads((HERE/'decode_trace_closed_audit_v1.json').read_text());database=Path(trace['trace_files'][0]['path'])
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
        capacity,uuid=connection.execute('SELECT totalMemory,uuid FROM TARGET_INFO_GPU WHERE id=5').fetchone()
    assert uuid==spec['serving_gpu_uuids'][5].removeprefix('GPU-')
    code="import ast,importlib.util,json,pathlib,hashlib; p=pathlib.Path(importlib.util.find_spec('vllm').origin).parent/'model_executor/models/gemma4.py'; text=p.read_text(); tree=ast.parse(text); node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Gemma4ForCausalLM'); ctor=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'); print(json.dumps(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),constructor=ast.get_source_segment(text,ctor))))"
    command=['docker','run','--rm','--read-only','--network','none','--cpus','1','--memory','128m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
        '--entrypoint','/usr/bin/python3',spec['image'],'-c',code]
    result=subprocess.run(command,capture_output=True,text=True,timeout=30);assert result.returncode==0,result.stderr;native=json.loads(result.stdout)
    assert native['sha256']=='16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3'
    proposed=dict(physical_GPU=5,GPU_UUID=spec['serving_gpu_uuids'][5],TP=1,PP=1,DP=1,context_length=32768,max_num_seqs=1,chunk_capacity=2048,activation_dtype='BF16',KV_dtype='BF16',QAT_unchanged=True)
    result=dict(CPU_only=True,GPU_jobs_admitted=0,model_startups=0,proposed=proposed,checkpoint=dict(file=str(file),bytes=file.stat().st_size,mtime_ns=file.stat().st_mtime_ns,header_bytes=length,header_tensor_count=len(tensors),represented_tensor_bytes=represented),
        capacity_bytes=capacity,conservative_separate_KV_bytes_for_one32768_context=kv,
        conditional_remaining_bytes={str(fraction):capacity*fraction-represented-kv for fraction in (.8,.9)},
        tied_embeddings=config.get('tie_word_embeddings',c.get('tie_word_embeddings')),native_model_source=native,
        hypothesis='Three independent singleton31B replicas on the5090s plus a native PP3 instance on the4090s could reduce mixed-architecture pipeline/feedback coupling. This is a new unqualified topology, not a measured speedup. First test only one5090 for actual memory admission and the exact original natural-cap sensitive prefix, then one original near32K prompt if all short gates pass.',
        limitations='Checkpoint bytes plus logical KV omit Marlin repacking/temporary peaks, packed-K-to-V duplication, allocator/compile/CUDA graph/workspace/activation costs, and possible runtime embedding/head duplication. The frozen constructor is retained to inspect aliasing; a header/tied-config flag does not establish actual allocation.0.9 would be a declared memory-budget change from the original0.8 policy. No precision reduction, KV aliasing, synthetic context, quality/MFU or performance claim.',
        next_decision='Prepare a bounded one-GPU memory/quality canary only after inspecting the native constructor; stop at original-correct loss or memory failure. New kernel/precision edits are unnecessary for this fit question. Any multi-replica successor still needs full1501/all1458-correct and600s complete-workload qualification.',
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),configuration,HERE/'decode_trace_analysis_v1.json')})
    save(HERE/'single5090_memory_plan_v1.json',result);print(json.dumps(dict(CPU_only=True,GPU_jobs_admitted=0,checkpoint_GiB=represented/2**30,KV_GiB=kv/2**30,capacity_GiB=capacity/2**30,conditional_remaining_GiB={k:v/2**30 for k,v in result['conditional_remaining_bytes'].items()},native_constructor=native['constructor'])))


if __name__=='__main__':plan()
