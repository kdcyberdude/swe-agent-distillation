"""Keep observer math unchanged and route all25 buffers through one owned pool."""
from contextlib import contextmanager
import math
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
import observer

class Tests(unittest.TestCase):
    def test_real_constructor_routes_exact49_buffers_and_retains_pool_owner(self):
        active=[];allocations=[];pools=[]
        class Pool:
            def __init__(self):pools.append(self)
        @contextmanager
        def use_pool(pool,device=None):
            active.append(pool)
            try:yield
            finally:active.pop()
        class Tensor:
            device='CPU_metadata_fixture'
            def __init__(self,shape=(1,),dtype='bf16',**kwargs):self.shape=(shape,) if isinstance(shape,int) else shape;self.dtype=dtype
            def data_ptr(self):return id(self)
        def allocate(shape,*args,**kwargs):
            if len(active)!=1:raise AssertionError('Observer allocation escaped its private pool')
            value=Tensor(shape,**kwargs);allocations.append((active[0],value));return value
        torch=ModuleType('torch');torch.bfloat16='bf16';torch.int64='i64'
        torch.empty=torch.zeros=torch.full=allocate;torch.cuda=SimpleNamespace(MemPool=Pool,use_mem_pool=use_pool)
        class Cache:
            modules=[]
            @classmethod
            def load_by_key_path(cls,*args):raise AssertionError('No native load in CPU fixture')
        codecache=ModuleType('torch._inductor.codecache');codecache.PyCodeCache=Cache
        graphs=ModuleType('vllm.compilation.cuda_graph');graphs.CUDAGraphWrapper=SimpleNamespace(_all_instances=[])
        quant=type('UnquantizedLinearMethod',(),{})
        modules=[(f'language_model.model.layers.{layer}.mlp.{role}',SimpleNamespace(quant_method=quant(),weight=Tensor())) for layer in (0,15) for role in ('gate_up_proj','down_proj')]
        model=SimpleNamespace(named_modules=lambda:modules,parameters=lambda:iter([Tensor()]))
        worker=SimpleNamespace(get_model=lambda:model)
        with patch.dict(sys.modules,{'torch':torch,'torch._inductor.codecache':codecache,'vllm.compilation.cuda_graph':graphs}):
            capture=observer.Capture(worker,[dict(sha256=f'{n:064x}') for n in range(8)])
        self.assertEqual(len(pools),1);self.assertIs(capture._observation_pool,pools[0]);self.assertFalse(active)
        self.assertEqual(len(allocations),49);self.assertTrue(all(pool is pools[0] for pool,value in allocations))
        self.assertEqual(sum(math.prod(v.shape)*(2 if v.dtype=='bf16' else 8) for pool,v in allocations),233768)


if __name__=='__main__':unittest.main()
