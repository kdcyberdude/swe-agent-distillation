"""Default-off local KV gradient retirement after the final contributing query tile."""
import ast
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = HERE / 'grpo-fullcycle-root-default-20261011-query-gradient-storage-v1.py'


def sources():
    spec = importlib.util.spec_from_file_location('query_storage_source', BASE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    core, pointwise, provider = module.sources()
    before = core
    seams = [
        ('        dk = torch.zeros_like(k,dtype=torch.float32)\n        dv = torch.zeros_like(v,dtype=torch.float32)',
         '''        streaming = window is not None
        dk = torch.zeros_like(k,dtype=torch.bfloat16 if streaming else torch.float32)
        dv = torch.zeros_like(v,dtype=torch.bfloat16 if streaming else torch.float32)
        carryk = carryv = None
        carry_start = None'''),
        ('            length,nkeys = end-start,end-kstart\n            for head in reversed(range(0,32,groups)):',
         '''            length,nkeys = end-start,end-kstart
            if streaming:
                workk = torch.zeros((k.shape[1],nkeys,dim),device=k.device,dtype=torch.float32)
                workv = torch.zeros_like(workk)
                if carryk is not None:
                    if carry_start+carryk.shape[1] != end or carry_start < kstart:
                        raise ValueError("Exact descending local carry key range")
                    offset = carry_start-kstart
                    workk[:,offset:offset+carryk.shape[1]].copy_(carryk)
                    workv[:,offset:offset+carryv.shape[1]].copy_(carryv)
                    del carryk,carryv
            else:
                workk,workv = dk[0,:,kstart:end],dv[0,:,kstart:end]
            for head in reversed(range(0,32,groups)):'''),
        ('                dk[0,head//groups,kstart:end].add_(groupk)\n                dv[0,head//groups,kstart:end].add_(groupv)',
         '                workk[head//groups].add_(groupk)\n                workv[head//groups].add_(groupv)'),
        ('        return dq,dk.to(torch.bfloat16),dv.to(torch.bfloat16)',
         '''            if streaming:
                # Future query tiles end at start: they cannot attend keys >=start.
                # Keep the overlap in FP32, with the original head/query add order.
                cut = start-kstart
                dk[0,:,start:end].copy_(workk[:,cut:])
                dv[0,:,start:end].copy_(workv[:,cut:])
                carryk,carryv = workk[:,:cut].clone(),workv[:,:cut].clone()
                carry_start = kstart
            del workk,workv
        return dq,dk if streaming else dk.to(torch.bfloat16),dv if streaming else dv.to(torch.bfloat16)''')]
    for old, new in seams:
        if core.count(old) != 1:
            raise ValueError('Exact local-retirement seam: ' + old)
        core = core.replace(old, new, 1)
    inverse = core
    for old, new in reversed(seams):
        if inverse.count(new) != 1:
            raise ValueError('One exact inverse retirement seam')
        inverse = inverse.replace(new, old, 1)
    if inverse != before:
        raise ValueError('Whole original query-storage inverse')
    ast.parse(core)
    return core, pointwise, provider


def create(torch, *, enabled=False):
    if not enabled:
        raise ValueError('Root admission required')
    core, pointwise, provider = sources()
    namespace = {}
    exec(compile(pointwise, __file__ + ':geometry', 'exec'), namespace)
    module = ModuleType('local_KV_gradient_retirement')
    module.__dict__['_fused_pack'] = namespace['_pointwise'](torch, provider._bind_kernel())
    exec(compile(core, __file__ + ':core', 'exec'), module.__dict__)
    return provider._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
