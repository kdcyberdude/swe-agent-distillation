"""Default-off, process-local registered expand binding; no fused GEMV."""
import hashlib
from pathlib import Path
from types import ModuleType
HERE=Path(__file__).resolve().parent
CANDIDATE=HERE/'e2b-grpo-inference-megakernel-resume-20261011-candidate-v1.py'
CANDIDATE_SHA='fa1a7499cfc45dee48c4633863848fd21e5da19b2ded62fbf05bc9604a366d48'
NAMESPACE='vllm_e2b_expand_b1r32_sm120_v1'
OP='expand'
CASES=((1536,),(2048,256,256),(12288,12288))
_ACTIVE=None
def require(value,message):
 if not value:raise ValueError(message)
def eligible(torch,getter,inputs,weights,output,meta,offset,add):
 if offset!=0 or add is not True or not isinstance(weights,(list,tuple)) or not weights:return False
 if not all(isinstance(t,torch.Tensor) for t in (inputs,output,*weights,*meta)):return False
 if inputs.dtype not in (torch.float32,torch.bfloat16) or output.dtype!=torch.bfloat16:return False
 if inputs.device.type!='cuda' or inputs.device.index!=0 or output.device!=inputs.device:return False
 if not inputs.is_contiguous() or inputs.ndim!=3 or tuple(inputs.shape[1:])!=(1,32):return False
 widths=tuple(w.shape[2] if w.ndim==4 else -1 for w in weights)
 if widths not in CASES or inputs.shape[0]!=len(widths):return False
 if tuple(output.shape)!=(1,sum(widths)) or not output.is_contiguous():return False
 if not all(w.dtype==torch.bfloat16 and w.device==inputs.device and tuple(w.shape)==(1,1,n,32) and w.is_contiguous() for w,n in zip(weights,widths)):return False
 if len(meta)!=7:return False
 if not all(t.device==inputs.device and t.dtype==torch.int32 and tuple(t.shape)==shape and t.is_contiguous() for t,shape in zip(meta[:5],((1,),(1,),(2,),(3,),(2,)))):return False
 if not (meta[5].device.type=='cpu' and meta[5].dtype==torch.bool and tuple(meta[5].shape)==(1,) and meta[6].device.type=='cpu' and meta[6].dtype==torch.int32 and tuple(meta[6].shape)==(1,)):return False
 # This existing CPU flag is already read by the native operation; no GPU scalar read.
 if meta[5].item():return False
 config=getter('expand',max_loras=2,batch=1,hidden_size=max(widths),rank=32,num_slices=len(widths),add_inputs=True)
 return config==dict(block_m=64,block_n=64 if len(widths)>1 else 128,block_k=32,num_warps=4,num_ctas=1,num_stages=2,max_nreg=None)
def install(native=None,punica=None,*,enabled=False,capability=None):
 global _ACTIVE
 require(type(enabled) is bool,'Explicit Boolean opt-in required')
 if not enabled or capability!=(12,0):return None
 require(_ACTIVE is None,'One immutable installation per fresh actor process; retain Library until process exit')
 raw=CANDIDATE.read_bytes();require(hashlib.sha256(raw).hexdigest()==CANDIDATE_SHA,'Frozen candidate changed')
 native_function=native._lora_expand.__wrapped__
 require(native_function.__globals__ is vars(native),'Exact registered native implementation globals required')
 original=native.lora_expand;torch=native.torch
 require(original is torch.ops.vllm.lora_expand and punica.PunicaWrapperGPU.add_expand.__globals__ is vars(punica) and punica.lora_expand is original,'Actual original Punica registered-op binding required')
 schema=original.default._schema;old_schema=str(schema)
 require(schema.name=='vllm::lora_expand' and not schema.returns and [a.name for a in schema.arguments if a.alias_info is not None and a.alias_info.is_write]==['output_tensor'],'Original exact output mutation schema required')
 candidate=ModuleType('_e2b_frozen_expand_candidate');candidate.__file__=str(CANDIDATE)
 exec(compile(raw,str(CANDIDATE),'exec'),vars(candidate))
 private=candidate.make_expand(native,enabled=True,capability=capability)
 counts={'eligible_calls':0,'native_fallback_calls':0}
 def implementation(inputs,lora_b_weights,output_tensor,token_lora_mapping,token_indices_sorted_by_lora_ids,num_tokens_per_lora,lora_token_start_loc,lora_ids,no_lora_flag_cpu,num_active_loras,offset_start=0,add_inputs=False):
  meta=(token_lora_mapping,token_indices_sorted_by_lora_ids,num_tokens_per_lora,lora_token_start_loc,lora_ids,no_lora_flag_cpu,num_active_loras)
  selected=eligible(torch,native.get_lora_op_configs,inputs,lora_b_weights,output_tensor,meta,offset_start,add_inputs)
  counts['eligible_calls' if selected else 'native_fallback_calls']+=1
  method=private if selected else original
  return method(inputs,lora_b_weights,output_tensor,*meta,offset_start=offset_start,add_inputs=add_inputs)
 library=torch.library.Library(NAMESPACE,'DEF')
 # Retain even a failed registration until process exit; never unregister live graphs.
 _ACTIVE=dict(status='initializing',library=library,original=original,implementation=implementation,private=private,counts=counts)
 library.define(old_schema.replace('vllm::lora_expand',OP,1));library.impl(OP,implementation,dispatch_key='CUDA')
 replacement=getattr(getattr(torch.ops,NAMESPACE),OP)
 require(str(replacement.default._schema).replace(NAMESPACE+'::'+OP,'vllm::lora_expand',1)==old_schema,'New operator schema differs from original')
 punica.lora_expand=replacement
 _ACTIVE.update(status='installed',replacement=replacement,punica=punica,schema=old_schema,
  counter_scope='Python implementation calls during eager/warmup/capture; GPU graph replays do not execute these counters',
  retirement='Immutable actor-process binding and Library retained until process exit; no in-process uninstall/reconfiguration')
 return _ACTIVE
def arm_before_capture(runner_class=None,native=None,punica=None,*,enabled=False,capability_read=None):
 require(type(enabled) is bool,'Explicit Boolean opt-in required')
 if not enabled:return None
 require(callable(capability_read),'Admitted post-device-initialization capability read required')
 original=runner_class.__init__
 def constructor(runner,*args,**kwargs):
  try:
   # GPUWorker.init_device constructs the runner after selecting/initializing CUDA.
   binding=install(native,punica,enabled=True,capability=capability_read())
   result=original(runner,*args,**kwargs);runner._e2b_expand_binding=binding
   return result
  finally:runner_class.__init__=original
 runner_class.__init__=constructor
 return original
if __name__=='__main__':print('HELD default-off; caller install requires explicit root-admitted new process, before any capture')
