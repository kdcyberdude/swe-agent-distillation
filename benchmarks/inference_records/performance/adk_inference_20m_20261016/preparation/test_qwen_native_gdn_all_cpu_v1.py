import pathlib,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
program='''import hashlib,json,pathlib,tempfile
from types import SimpleNamespace as NS
import torch
import inference_qwen_native_gdn_all_worker as m
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
meta=GDNAttentionMetadata(num_prefills=1,num_prefill_tokens=1632,num_decodes=0,num_decode_tokens=0,num_spec_decodes=0,num_spec_decode_tokens=0,num_actual_tokens=1632,
 has_initial_state=torch.tensor([False]),non_spec_query_start_loc=torch.tensor([0,1632]),non_spec_state_indices_tensor=torch.arange(10)[1::5][:1],
 prefill_state_indices=torch.arange(10)[1::5][:1],prefill_has_initial_state=torch.tensor([False]),prefill_query_start_loc=torch.tensor([0,1632]))
sentinels=[object() for _ in range(9)];layers=[];calls=[]
def make(i):
 layer=NS(prefix=f'model.layers.{i}.linear_attn',enable_fused_gdn_decode=True,kv_cache=[torch.ones(3,4,2)*i,torch.ones(3,2,2)*i])
 def core(*,mixed_qkv,b,a,core_attn_out):
  calls.append(i);core_attn_out.fill_(i+1);layer.kv_cache[0][1].add_(1);layer.kv_cache[1][1].add_(2);return sentinels[i]
 def packed(qkvz,ba,out):
  assert layer._forward_core(mixed_qkv=qkvz,b=ba,a=ba,core_attn_out=out) is sentinels[i];out.mul_(2);return sentinels[i]
 layer._forward_core=core;layer._forward_core_fused_norm_packed=packed;return layer
layers=[make(i) for i in range(9)]
def load(self,*,load_dummy_weights=False):
 self.parallel_config=NS(rank=3);self.native_snapshot=dict(armed=False,captures=[]);self.fingerprints=[]
 self.get_model=lambda:NS(named_modules=lambda:[(f'language_model.model.layers.{i}.linear_attn',layer) for i,layer in enumerate(layers)])
def report(self,directory):
 folder=pathlib.Path(directory)/'gpu-CPU_ONLY';folder.mkdir();(folder/'report.json').write_text('{}');return dict(uuid='CPU_ONLY',rank=3)
m.NativeFingerprintWorker.load_model=load;m.NativeFingerprintWorker.native_snapshot_report=report
m.get_forward_context=lambda:NS(attn_metadata={layer.prefix:meta for layer in layers})
worker=object.__new__(m.NativeGDNAllWorker);worker.load_model();q=torch.ones(1632,4,dtype=torch.bfloat16);ba=torch.ones(1632,2,dtype=torch.bfloat16)
assert layers[0]._forward_core_fused_norm_packed(q,ba,torch.empty(1632,2,2,dtype=torch.bfloat16)) is sentinels[0]
assert not any(worker.gdn_layers.values());worker.native_snapshot_arm()
for rows in (1632,1632,839):
 meta.num_actual_tokens=rows
 for i,layer in enumerate(layers):
  out=torch.empty(rows,2,2,dtype=torch.bfloat16);assert layer._forward_core_fused_norm_packed(q[:rows],ba[:rows],out) is sentinels[i]
  snapshot=worker.gdn_layers[f'language_model.model.layers.{i}.linear_attn'][-1]
  assert torch.equal(snapshot['core_output'],torch.full_like(out,i+1)) and torch.equal(snapshot['packed_output'],torch.full_like(out,2*(i+1)))
  assert torch.equal(snapshot['after_conv'],snapshot['before_conv']+1) and torch.equal(snapshot['after_ssm'],snapshot['before_ssm']+2)
assert calls==[0]+list(range(9))*3
q.zero_();ba.zero_();assert all(v[0]['mixed_qkvz'].sum()>0 for v in worker.gdn_layers.values())
directory=pathlib.Path(tempfile.mkdtemp());result=worker.native_snapshot_report(directory);assert result['native_GDN_full']==27
saved=json.loads((directory/'gpu-CPU_ONLY/report.json').read_text())
for row in saved['native_GDN_full']:
 values=torch.load(directory/'gpu-CPU_ONLY'/row['file'],weights_only=True)
 for name,value in values.items():
  raw=torch.empty(value.numel(),dtype=value.dtype,device='cpu').copy_(value.reshape(-1)).view(torch.uint8).numpy().tobytes()
  assert hashlib.sha256(raw).hexdigest()==row['tensors'][name]['sha256']
proof=dict(passed=True,model_startups=0,worker_sha256=hashlib.sha256(pathlib.Path(m.__file__).read_bytes()).hexdigest(),actual_worker_load_and_wrappers=True,
 nine_independent_layer_closures=True,original_return_object=True,unarmed_no_snapshots=True,three_real_chunk_counts=True,selected_state_cpu_copies=True,
 native_core_vs_gated_output_distinct=True,report_all_tensor_checksums=True,singleton_stride5_metadata=True,
 scope='CPU exact serving image with real GDNAttentionMetadata/BF16 tensors and9independent fake layers. Base loading/FP8/headreport/nativeGDN arithmetic explicitly stubbed; fullGDN snapshots retained onCPU, no GPU/precision/performance/quality claim.')
pathlib.Path('/proof/qwen_native_gdn_all_worker_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\\n');print(json.dumps(proof))
'''
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','-e','PYTHONPATH=/source','--mount',f'type=bind,source={perf},target=/source,readonly','--mount',f'type=bind,source={d},target=/proof','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
