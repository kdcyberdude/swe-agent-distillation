"""Exact registered Task128/129 real-capture bridge; device work only after admission."""
from pathlib import Path
import hashlib,importlib.util,sys
from contract import validate_capture_gate
from recipe import metadata_recipe

def payloads(spec,selected):
 path=Path(spec['native_capture_v24']['torch_zip_reader'])
 if spec['source_sha256'].get(str(path))!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Exact stdlib tensor reader must be pinned')
 module_spec=importlib.util.spec_from_file_location('capture_v24_tensor_reader',path);module=importlib.util.module_from_spec(module_spec);sys.modules[module_spec.name]=module;module_spec.loader.exec_module(module)
 result={}
 for kind,item in selected.items():
  tensors=module.read(item['payload']);report=item['report']
  for name,tensor in tensors.items():
   meta=report['metadata'][name]
   if tensor['shape']!=meta['shape'] or tensor['dtype']!=meta['dtype'] or tensor['stride']!=meta.get('retained_stride',meta.get('stride')) or hashlib.sha256(tensor['payload']).hexdigest()!=report['tensor_sha256'][name]:raise ValueError('Actual native tensor payload/schema changed')
  result[kind]=tensors
 return result

def pack_abgate(a,b,gate):
 if len(a)!=5*48*2 or len(b)!=5*48*2 or len(gate)!=5*6144*2:raise ValueError('Original BF16 A/B/gate byte extents required')
 return b''.join(a[r*96:(r+1)*96]+b[r*96:(r+1)*96]+gate[r*12288:(r+1)*12288] for r in range(5))

def bind(bundle):
 # validate_capture_gate rejects missing/live/failed evidence before any tensor import.
 parent,selected=validate_capture_gate(bundle.spec)
 recipe=metadata_recipe(selected['gdn']['report'],selected['fp8']['report']);raw=payloads(bundle.spec,selected)
 import torch
 runtime=bundle.runtime
 if runtime.mode!='onepass' or runtime._is_compiled or (bundle.spec['num_workers'],bundle.spec['num_local_schedulers'],bundle.spec['num_remote_schedulers'],bundle.spec['use_cutlass_kernel'])!=(4,4,0,False):raise ValueError('Fresh stage5-compatible W4/S4 original operation runtime required')
 owners=[]
 def upload(data,dtype,shape):
  value=torch.frombuffer(bytearray(data),dtype=dtype).reshape(shape).clone().to(device=bundle.stream.device)
  owners.append(value);return value
 def tensor(kind,name,dtype):
  item=raw[kind][name];return upload(item['payload'],dtype,item['shape'])
 def attach(values,prefix):return [runtime.attach_input(value,prefix+str(i)) for i,value in enumerate(values)]
 with torch.cuda.stream(bundle.stream):
  # No requantization: uint8 is the Task128 ABI for original E4M3 bits.
  a=tensor('fp8','a',torch.uint8);w=tensor('fp8','weight',torch.uint8);sa=tensor('fp8','a_scale',torch.float32);sw=tensor('fp8','weight_scale',torch.float32)
  runtime.qwen_original_fp8_n64_layer(*attach([a,w,sa,sw,bundle.outputs['fp8_k17408']],'capture_v24_fp8_'))
  qkv=tensor('gdn','mixed_qkv',torch.bfloat16)
  abgate=upload(pack_abgate(raw['gdn']['a']['payload'],raw['gdn']['b']['payload'],raw['gdn']['output_gate']['payload']),torch.bfloat16,[5,6240])
  alog=tensor('gdn','A_log',torch.float32).view(1,48);bias=tensor('gdn','dt_bias',torch.bfloat16).view(1,48);norm=tensor('gdn','norm_weight',torch.bfloat16).view(1,128)
  before=tensor('gdn','before_state',torch.float32)
  # Only null0 is initialized. Active rows are exact original selected rows,
  # never duplicated, cast, padded or synthesized.
  state=torch.empty((6,48,128,128),dtype=torch.float32,device=bundle.stream.device);state[0].zero_();state[1:].copy_(before);owners.append(state)
  control=torch.tensor(recipe['Task129']['control_int32'],dtype=torch.int32,device=bundle.stream.device).view(1,8);owners.append(control)
  runtime.qwen_original_gdn_mtp5_layer(*attach([qkv,abgate,alog,bias,norm,control,state.view(6,786432),bundle.outputs['gdn_output']],'capture_v24_gdn_'))
  native_output=tensor('gdn','native_output',torch.bfloat16);native_after=tensor('gdn','after_state',torch.float32);native_fp8=tensor('fp8','native_output',torch.bfloat16)
 return {'retained_tensors':owners,'candidate_state':state,'native_GDN_state_before':before,'native_GDN_state_after':native_after,'native_GDN_output':native_output.view(5,6144),'native_FP8_output':native_fp8,'recipe':recipe,'scope':'One Task128 fullK projection and one Task129 postconv operation; independent captures, not model decoding/trained-MTP integration'}
