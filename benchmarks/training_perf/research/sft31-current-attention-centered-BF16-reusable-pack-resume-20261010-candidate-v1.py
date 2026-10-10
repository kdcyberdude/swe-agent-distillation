"""Default-off grouped pack reuse; no framework import or device allocation here."""
import hashlib
import linecache
from pathlib import Path
from types import ModuleType

H=Path(__file__).resolve().parent
CORES={
 'local':('sft31-current-attention-centered-BF16-resume-20261010-candidate-v1.py',
          'f72d4a29b4ef44c242e489b480a03e33b41d4a035b2fefe1b4fa296426f29e7a',2),
 'global':('sft31-current-attention-centered-BF16-global-resume-20261010-candidate-v1.py',
           '66c6a508fc2287390a1063c6da097b294feb8003294fafa560c73b7d90639dfa',8)}
def seams(group):
    old='    def dual(a,b,phase):\n        # First operand FP32, second exactly represented BF16; two-term residual.\n        if a.dtype != torch.float32:\n            raise ValueError("Retain P/dS in FP32 before decomposition")\n        high = a.to(torch.bfloat16)\n        low = (a-high.float()).to(torch.bfloat16)\n        return mm(high,b,phase)+mm(low,b,phase)\n'
    new='    pack_ledger = dict(forward_pack_calls=0,backward_pack_calls=0,forward_packed_elements=0,backward_packed_elements=0)\n    def pack(a,phase):\n        if a.dtype != torch.float32:\n            raise ValueError("Retain P/dS in FP32 before decomposition")\n        high = a.to(torch.bfloat16)\n        low = (a-high.float()).to(torch.bfloat16)\n        pack_ledger[phase+"_pack_calls"] += 1\n        pack_ledger[phase+"_packed_elements"] += a.numel()\n        return high,low\n    def product(high,low,b,phase):\n        return mm(high,b,phase)+mm(low,b,phase)\n    def dual(a,b,phase):\n        high,low = pack(a,phase)\n        return product(high,low,b,phase)\n'
    return [
      (old,new),
      (f'                qpart = dual(ds.reshape({group}*length,nkeys),gk,"backward")',
       f'                ds_high,ds_low = pack(ds,"backward")\n                qpart = product(ds_high.reshape({group}*length,nkeys),ds_low.reshape({group}*length,nkeys),gk,"backward")'),
      ('                groupk,groupv = None,None',
       '                p_high,p_low = pack(p,"backward")\n                groupk,groupv = None,None'),
      ('                    pk = dual(ds[h].transpose(0,1),qheads[h],"backward")',
       '                    pk = product(ds_high[h].transpose(0,1),ds_low[h].transpose(0,1),qheads[h],"backward")'),
      ('                    pv = dual(p[h].transpose(0,1),inheads[h],"backward")',
       '                    pv = product(p_high[h].transpose(0,1),p_low[h].transpose(0,1),inheads[h],"backward")'),
      ('                del p,gq,gk,gv,incoming,dp,delta,ds,qpart,qheads,inheads,groupk,groupv,pk,pv',
       '                del p,gq,gk,gv,incoming,dp,delta,ds,qpart,qheads,inheads,groupk,groupv,pk,pv,ds_high,ds_low,p_high,p_low'),
      ('    return SimpleNamespace(forward=forward,vjp=vjp,ledger=ledger,flags=flags,',
       '    return SimpleNamespace(forward=forward,vjp=vjp,ledger=ledger,flags=flags,pack_ledger=pack_ledger,')
    ]
def transform(source,scope):
    for old,new in seams(CORES[scope][2]):
        if source.count(old)!=1:raise ValueError('One exact pack-reuse seam')
        source=source.replace(old,new,1)
    return source
def inverse(source,scope):
    for old,new in reversed(seams(CORES[scope][2])):
        if source.count(new)!=1:raise ValueError('One exact pack-reuse inverse')
        source=source.replace(new,old,1)
    return source
def render(scope):
    path,pin,_=CORES[scope]
    raw=(H/path).read_bytes()
    if len(raw)>32768 or hashlib.sha256(raw).hexdigest()!=pin:
        raise ValueError('Frozen earned centered core pin')
    source=raw.decode();new=transform(source,scope)
    if inverse(new,scope)!=source:raise ValueError('Exact original core inverse')
    return new
def bind(scope):
    source=render(scope);name=str(Path(__file__).resolve())+':'+scope
    linecache.cache[name]=(len(source),None,source.splitlines(True),name)
    module=ModuleType('private_centered_reusable_pack_'+scope);module.__file__=name
    exec(compile(source,name,'exec'),module.__dict__)
    return module
def create(torch,*,scope='local',enabled=False):
    if not enabled:raise RuntimeError('Reusable packing requires explicit admission')
    return bind(scope).create(torch,enabled=True)
