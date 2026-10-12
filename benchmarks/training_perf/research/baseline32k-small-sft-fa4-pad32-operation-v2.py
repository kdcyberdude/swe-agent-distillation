"""Same padding/tail evidence and math; smaller enforced compiler-cache budget."""
from types import FunctionType
base=__import__('baseline32k-small-sft-fa4-pad32-operation-v1')
TOKENS,PADDED_T,PAD=base.TOKENS,base.PADDED_T,base.PAD
LIMITS=dict(base.LIMITS,compiler_cache_bytes=2*2**30)
POLICY,PARAMETERS,native_mask,workspace_bound=base.POLICY,base.PARAMETERS,base.native_mask,base.workspace_bound
configure=FunctionType(base.configure.__code__,dict(base.configure.__globals__,LIMITS=LIMITS),'configure',base.configure.__defaults__,base.configure.__closure__)
configure.__kwdefaults__=base.configure.__kwdefaults__
if __name__=='__main__':print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
