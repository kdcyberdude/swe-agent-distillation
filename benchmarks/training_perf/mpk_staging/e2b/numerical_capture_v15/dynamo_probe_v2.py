"""Admitted CPU-only TorchDynamo hook lifecycle surrogate, never GPU inference."""
import json,sys
from pathlib import Path
import torch

def no_init(*args,**kwargs):raise RuntimeError('CPU CUDA init tripwire')
def no_lazy(*args,**kwargs):raise RuntimeError('CPU CUDA lazy-init tripwire')
def no_current(*args,**kwargs):raise RuntimeError('CPU CUDA current-device tripwire')
def no_properties(*args,**kwargs):raise RuntimeError('CPU CUDA properties tripwire')
def unavailable():return False
def no_devices():return 0
torch.cuda.init=no_init;torch.cuda._lazy_init=no_lazy
torch.cuda.current_device=no_current;torch.cuda.get_device_properties=no_properties
torch.cuda.is_available=unavailable;torch.cuda.device_count=no_devices

class Act(torch.nn.Module):
    def forward(self,x):return torch.nn.functional.gelu(x.chunk(2,-1)[0],approximate='tanh')*x.chunk(2,-1)[1]
class MLP(torch.nn.Module):
    def __init__(self,act):super().__init__();self.gate_up_proj=torch.nn.Linear(4,8,bias=False);self.act_fn=act;self.down_proj=torch.nn.Linear(4,4,bias=False)
    def forward(self,x):return self.down_proj(self.act_fn(self.gate_up_proj(x)))
class Model(torch.nn.Module):
    def __init__(self):super().__init__();act=Act();self.a=MLP(act);self.b=MLP(act)
    def forward(self,x):return self.b(self.a(x))
model=Model();compiled=torch.compile(model,backend='eager',fullgraph=True)
x=torch.ones(1,4);before=compiled(x);events=[];rows={}
for name,mlp in [('a',model.a),('b',model.b)]:
    def hook(module,args,out,label=name):
        events.append((label,torch.compiler.is_compiling()))
        rows[label]=out.detach().clone()
    mlp.gate_up_proj.register_forward_hook(hook)
try:
    after=compiled(x);first={k:v.tolist() for k,v in rows.items()};event_first=list(events)
    rows.clear();events.clear();third=compiled(2*x)
    result={'completed':True,'first_hook_events':event_first,'second_hook_events':events,'first_rows':first,'second_rows':{k:v.tolist() for k,v in rows.items()},'warm_output_unchanged':torch.equal(before,after),'CUDA_initialization':False,'scope':'CPU Dynamo eager backend only, not vLLM no-guards/AOT or CUDA graph replay proof'}
except BaseException as error:
    result={'completed':False,'error':str(error),'type':type(error).__name__,'events':events,'CUDA_initialization':False}
Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('first_rows','second_rows')},indent=2))
