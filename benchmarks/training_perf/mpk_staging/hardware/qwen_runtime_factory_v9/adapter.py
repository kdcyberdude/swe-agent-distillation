"""Actual original represented operands → Task128x2/guarded129 graph binding.

Never called without an already admitted actual RuntimeBundle. This is an
independent operation adapter, not model generation or trained-MTP drafting support.
"""
from pathlib import Path
import hashlib,json
from capture_contract import validate_capture_gate

def bind(bundle,fp8_directory):
 gate,report=validate_capture_gate(bundle.spec) # BEFORE Torch import/load/upload
 import torch
 runtime=bundle.runtime
 if runtime.mode!='onepass' or runtime._is_compiled or (bundle.spec['num_workers'],bundle.spec['num_local_schedulers'],bundle.spec['num_remote_schedulers'],bundle.spec['use_cutlass_kernel'])!=(4,4,0,False):raise ValueError('Actual fresh Qwen v10 operation runtime required')
 directory=Path(fp8_directory);manifest=json.loads((directory/'manifest.json').read_text())
 if bundle.spec['source_sha256'].get(str(directory/'manifest.json'))!=hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest():raise ValueError('Original FP8 manifest must be admitted')
 def upload(name,dtype):
  record=manifest['files'][name];path=directory/name;raw=path.read_bytes()
  digest=hashlib.sha256(raw).hexdigest()
  if digest!=record['sha256'] or bundle.spec['source_sha256'].get(str(path))!=digest:raise ValueError('Original FP8 operand bytes changed')
  return torch.frombuffer(bytearray(raw),dtype=dtype).reshape(record['shape']).clone().to(device=bundle.stream.device)
 references=[];tensors=[]
 with torch.cuda.stream(bundle.stream):
  for k in (128,17408):
   # Original E4M3 representations are uploaded as bytes, never requantized.
   a=upload(f'a_k{k}.bin',torch.uint8);w=upload(f'w_k{k}.bin',torch.uint8)
   sa=upload(f'as_k{k}.bin',torch.float32);sw=upload(f'ws_native_k{k}.f32',torch.float32)
   y=bundle.outputs['fp8_k'+str(k)]
   actual=[a,w,sa,sw,y]
   symbols=[runtime.attach_input(t,name=f'qwen_fp8_k{k}_{i}') for i,t in enumerate(actual)]
   runtime.qwen_original_fp8_n64_layer(*symbols);tensors+=actual
  snapshot=torch.load(gate['payload_path'],map_location='cpu',weights_only=True)
  for name,value in snapshot.items():
   expected=report['metadata'][name]
   if list(value.shape)!=expected['shape'] or str(value.dtype)!=expected['dtype']:raise ValueError('Actual loaded GDN rank/dtype differs')
   raw=value.contiguous().view(torch.uint8).numpy().tobytes()
   if hashlib.sha256(raw).hexdigest()!=report['tensor_sha256'][name]:raise ValueError('Captured tensor represented bytes differ')
  gpu={k:v.to(device=bundle.stream.device) for k,v in snapshot.items()}
  p=report['plan'];controls=[0,5,p['native_accepted_count'],*p['compact_state_slots']]
  qkv=gpu['mixed_qkv'].contiguous();abgate=torch.cat((gpu['a'],gpu['b'],gpu['output_gate'].view(5,6144)),dim=1).contiguous()
  state=torch.zeros((6,48,128,128),dtype=torch.float32,device=bundle.stream.device);state[1:].copy_(gpu['before_state'])
  control=torch.tensor(controls,dtype=torch.int32,device=bundle.stream.device).view(1,8)
  buffers=[qkv,abgate,gpu['A_log'].view(1,48),gpu['dt_bias'].view(1,48),gpu['norm_weight'].view(1,128),control,state.view(6,786432),bundle.outputs['gdn_output']]
  symbols=[runtime.attach_input(t,name='qwen_original_gdn_'+str(i)) for i,t in enumerate(buffers)]
  runtime.qwen_original_gdn_mtp5_layer(*symbols);tensors+=buffers
  references=[gpu['native_output'],gpu['after_state']]
 # Runtime.attach_input retains actual external tensors; return extra owner
 # references and native before/after snapshots for independent numeric audit.
 return {'tensors':tensors,'native_GDN_output':references[0],'native_GDN_state_after':references[1],'native_GDN_state_before':gpu['before_state'],'candidate_state':state,'scope':'two FP8 projection operations plus one post-conv GDN operation; no model/MTP executor'}
