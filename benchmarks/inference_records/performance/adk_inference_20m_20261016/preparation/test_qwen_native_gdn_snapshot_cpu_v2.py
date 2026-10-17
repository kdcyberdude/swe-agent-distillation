import hashlib,json,pathlib,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
program='''import hashlib,json,pathlib,tempfile
from types import SimpleNamespace as NS
import torch
import inference_qwen_native_gdn_snapshot_worker_v2 as m
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
meta=GDNAttentionMetadata(num_prefills=1,num_prefill_tokens=8,num_decodes=0,num_decode_tokens=0,num_spec_decodes=0,num_spec_decode_tokens=0,num_actual_tokens=8,
 has_initial_state=torch.tensor([False]),non_spec_query_start_loc=torch.tensor([0,8]),non_spec_state_indices_tensor=torch.tensor([1]),
 prefill_state_indices=torch.arange(10)[1::5][:1],prefill_has_initial_state=torch.tensor([False]),prefill_query_start_loc=torch.tensor([0,8]),
 chunk_indices=torch.tensor([[0,0]]),chunk_offsets=torch.tensor([0,1]))
layer=NS(prefix='model.layers.36.linear_attn',enable_fused_gdn_decode=True,kv_cache=[torch.ones(3,4,2),torch.ones(3,2,2)])
calls=[];sentinel=object()
def core(*,mixed_qkv,b,a,core_attn_out):
 calls.append('core');core_attn_out.fill_(3);layer.kv_cache[0][1].add_(1);layer.kv_cache[1][1].add_(2)
 return sentinel
def packed(qkvz,ba,out):
 calls.append('packed');result=layer._forward_core(mixed_qkv=qkvz,b=ba,a=ba,core_attn_out=out);assert result is sentinel
 out.mul_(2);return sentinel
layer._forward_core=core;layer._forward_core_fused_norm_packed=packed
def load(self,*,load_dummy_weights=False):
 self.native_snapshot=dict(armed=False,captures=[]);self.parallel_config=NS(rank=3)
 self.get_model=lambda:NS(named_modules=lambda:[('language_model.model.layers.36.linear_attn',layer)])
def report(self,directory):
 folder=pathlib.Path(directory)/'gpu-CPU_ONLY';folder.mkdir();(folder/'report.json').write_text('{}')
 return dict(uuid='CPU_ONLY',rank=3)
m.NativeSnapshotWorker.load_model=load;m.NativeSnapshotWorker.native_snapshot_report=report
m.get_forward_context=lambda:NS(attn_metadata={layer.prefix:meta})
worker=object.__new__(m.NativeGDNSnapshotWorker);worker.load_model()
q=torch.ones(8,4,dtype=torch.bfloat16);ba=torch.ones(8,2,dtype=torch.bfloat16);out=torch.empty(8,2,2,dtype=torch.bfloat16)
assert layer._forward_core_fused_norm_packed(q,ba,out) is sentinel and len(worker.gdn_captures)==0
worker.native_snapshot_arm()
for i in range(3):assert layer._forward_core_fused_norm_packed(q,ba,out) is sentinel
assert calls==['packed','core']*4 and len(worker.gdn_captures)==3
c=worker.gdn_captures[0]
assert torch.equal(c['core_output'],torch.full_like(out,3)) and torch.equal(c['packed_output'],torch.full_like(out,6))
assert torch.equal(c['after_conv'],c['before_conv']+1) and torch.equal(c['after_ssm'],c['before_ssm']+2)
q.zero_();ba.zero_();out.zero_();assert c['mixed_qkvz'].sum()>0 and c['ba'].sum()>0 and c['packed_output'].sum()>0
try:layer._forward_core_fused_norm_packed(q,ba,out)
except ValueError:pass
else:raise AssertionError('Fourth capture accepted')
directory=pathlib.Path(tempfile.mkdtemp());result=worker.native_snapshot_report(directory);assert result['native_GDN36']==3
saved=json.loads((directory/'gpu-CPU_ONLY/report.json').read_text())
for row in saved['native_GDN36']:
 values=torch.load(directory/'gpu-CPU_ONLY'/row['file'],weights_only=True)
 for name,value in values.items():assert hashlib.sha256(torch.empty(value.numel(),dtype=value.dtype).copy_(value.reshape(-1)).view(torch.uint8).numpy().tobytes()).hexdigest()==row['tensors'][name]['sha256']
proof=dict(passed=True,model_startups=0,worker_sha256=hashlib.sha256(pathlib.Path(m.__file__).read_bytes()).hexdigest(),
 installed_metadata_dataclass=True,actual_worker_load_model_and_wrappers=True,pass_through_identity=True,original_delegate_order=True,
 independent_full_tensor_state_copies=True,bounded_three_calls=True,report_file_tensor_checksums=True,
 scope='CPU test inside exact serving image using real installed GDNAttentionMetadata. Base model loading/head report/forward context/native math are explicit stubs; no GPU/numerical/performance/quality claim.')
pathlib.Path('/proof/qwen_native_gdn_snapshot_worker_cpu_v2.json').write_text(json.dumps(proof,indent=2)+'\\n');print(json.dumps(proof))
'''
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','-e','PYTHONPATH=/source','--mount',f'type=bind,source={perf},target=/source,readonly','--mount',f'type=bind,source={d},target=/proof','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
