"""Generate a real MPK E2B MLP task chain from a rebuilt isolated stage.

CPU-only metadata/code generation, no weights or fake generated model tokens.
Does not call PersistentKernel.compile(), which also loads/initializes launchers.
Run only in a primary-coordinator-admitted CPU build slot.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

parser=argparse.ArgumentParser()
parser.add_argument('--stage',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--target',type=int,choices=(89,120),required=True)
a=parser.parse_args()
sys.path.insert(0,str(a.stage/'python'))
# This is a defensive tripwire, not a replacement CUDA implementation. Any
# accidental imported-device query fails BEFORE touching the CUDA runtime.
import torch

def prohibited(*args,**kwargs):
    raise RuntimeError('CPU-only graph preparation attempted CUDA access')
for name in ('_lazy_init','init','is_available','device_count','current_device',
             'get_device_capability','get_device_properties','set_device'):
    setattr(torch.cuda,name,prohibited)
import mirage
from mirage.mpk.persistent_kernel import PersistentKernel
origin=Path(mirage.__file__).resolve()
if not origin.is_relative_to(a.stage.resolve()):
    raise RuntimeError('Mirage import escaped immutable stage')
r=PersistentKernel.__new__(PersistentKernel)
r._PersistentKernel__finalized__=True
r._is_compiled=False
r.target_cc=a.target
r.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
def t(name,shape):return r.new_tensor(shape,dtype=mirage.bfloat16,name=name)
x=t('chain_x',(1,1536));w=t('chain_norm_weight',(1536,));n=t('chain_norm',(1,1536))
gu=t('chain_gate_up_weight',(12288,1536));u=t('chain_gate_up',(1,12288))
g=t('chain_gelu_up',(1,6144));dw=t('chain_down_weight',(1536,6144));out=t('chain_down',(1,1536))
r.gemma4_rmsnorm_layer(x,w,n)
r.gemma4_linear_layer(n,gu,u)
r.gemma4_elementwise_layer(6,u,g)
r.gemma4_linear_layer(g,dw,out)
result=r.kn_graph.generate_task_graph(num_gpus=1,my_gpu_id=0)
a.output.mkdir(parents=True,exist_ok=False)
for key,name in [('cuda_code','chain.cu'),('json_file','chain_task_graph.json')]:
    (a.output/name).write_text(result[key])
receipt={'scope':'real MPK symbolic E2B1536/6144 MLP chain CPU code generation; no weights/GPU/runtime/numerical result',
         'target':a.target,'stage':str(a.stage.resolve()),'mirage_origin':str(origin),
         'generated_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir() if p.is_file()}}
(a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
