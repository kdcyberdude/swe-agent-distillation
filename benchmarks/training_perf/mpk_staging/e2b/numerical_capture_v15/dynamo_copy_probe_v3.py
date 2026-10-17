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
from compiled_buffers import install_mlp_copies
model=Model();records={};handles=[]
for name,mlp in [('a',model.a),('b',model.b)]:
    def record(n):return {'x':torch.zeros(1,n),'native':torch.zeros(1,n//2 if n==8 else 8),'row_count':torch.zeros(1,dtype=torch.int64),'out_row_count':torch.zeros(1,dtype=torch.int64)}
    row={'linear':record(4),'gelu':record(8)}
    # Linear maps4->8; GELU maps8->4.
    row['linear']['native']=torch.zeros(1,8)
    records[name]=row;install_mlp_copies(mlp,row,handles)
compiled=torch.compile(model,backend='eager',fullgraph=True)
x=torch.ones(1,4)
with torch.no_grad():
    reference=model(x).clone()
    first=compiled(x);before={name:r['linear']['x'].clone() for name,r in records.items()}
    for r in records.values():
        for op in r.values():op['row_count'].zero_();op['out_row_count'].zero_()
    second=compiled(2*x)
    checks={name:{'input_refreshed':not torch.equal(before[name],r['linear']['x']),
                   'counts_refreshed':all(int(op[key].item())==1 for op in r.values() for key in ('row_count','out_row_count')),
                   'gate_to_gelu_exact':torch.equal(r['linear']['native'],r['gelu']['x'])}
            for name,r in records.items()}
result={'completed':True,'shared_activation':model.a.act_fn is model.b.act_fn,'checks':checks,'native_output_exact':torch.equal(first,reference),'CUDA_initialization':False,'scope':'CPU Dynamo eager-backend precompile-copy replay only; no CUDA graph/vLLM claim'}
assert all(all(v.values()) for v in checks.values()) and result['native_output_exact']
Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
