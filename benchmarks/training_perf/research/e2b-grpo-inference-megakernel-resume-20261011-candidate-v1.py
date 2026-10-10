"""Default-off SM120/B1/rank32 launch specialization of installed LoRA expand."""
import hashlib
from pathlib import Path
from types import FunctionType

EXPAND=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/ops/triton_ops/lora_expand_op.py')
EXPAND_SHA='caa1b9dcfc877af1d95fdbe8302efedfb061c3c63709897a4d905264e5464005'
WIDTHS=(256,512,1536,2048,4096,6144,8960,12288)

def require(value,message):
 if not value:raise ValueError(message)

def specialize_config(original,op_type,**kwargs):
 require(op_type=='expand' and kwargs['batch']==1 and kwargs['rank']==32 and kwargs['max_loras']==2
  and kwargs['num_slices'] in (1,2,3) and kwargs['hidden_size'] in WIDTHS and kwargs['add_inputs'] is True,
  'Only represented B1/rank32/one-adapter native expand cases are admitted')
 config=original(op_type,**kwargs)
 expected=dict(block_m=64,block_n=64 if kwargs['num_slices']>1 else 128,block_k=32,
  num_warps=4,num_ctas=1,num_stages=2,max_nreg=None)
 require(config==expected,'Exact installed default launch configuration required; tuned or changed backend rejects')
 return {**config,'block_m':16}

def make_expand(module,*,enabled=False,capability=None):
 require(type(enabled) is bool,'Explicit Boolean opt-in required')
 original=module._lora_expand
 if not enabled:return original
 require(capability==(12,0),'Only SM120 operation screen admitted')
 path=Path(module.__file__).resolve()
 require(path==EXPAND and hashlib.sha256(path.read_bytes()).hexdigest()==EXPAND_SHA,'Installed expand source changed')
 function=original.__wrapped__
 require(function.__globals__ is vars(module),'Original inference-decorated module function required')
 native_getter=module.get_lora_op_configs
 def getter(op_type,**kwargs):return specialize_config(native_getter,op_type,**kwargs)
 namespace={**vars(module),'get_lora_op_configs':getter}
 private=FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
 private.__kwdefaults__=function.__kwdefaults__
 return module.torch.inference_mode()(private)
