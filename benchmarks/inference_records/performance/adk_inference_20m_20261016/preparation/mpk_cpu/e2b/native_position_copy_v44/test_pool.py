"""Keep observer math unchanged and route all25 buffers through one owned pool."""
import ast
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
import observer

HERE=Path(__file__).resolve().parent


class Tests(unittest.TestCase):
    def test_only_original_allocation_block_is_wrapped_in_the_private_pool(self):
        old=ast.parse((HERE.parent/'native_state_capture_v41/observer.py').read_text())
        new=ast.parse((HERE/'observer.py').read_text())
        capture=next(n for n in new.body if isinstance(n,ast.ClassDef) and n.name=='Capture')
        init=next(n for n in capture.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        body=[];seen=0
        for node in init.body:
            if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='self._observation_pool':
                self.assertEqual(ast.unparse(node.value),'torch.cuda.MemPool()');seen+=1
            elif isinstance(node,ast.With) and ast.unparse(node.items[0].context_expr)=='torch.cuda.use_mem_pool(self._observation_pool, device=device)':
                body.extend(node.body);seen+=1
            else:body.append(node)
        self.assertEqual(seen,2);init.body=body
        old_capture=next(n for n in old.body if isinstance(n,ast.ClassDef) and n.name=='Capture')
        old_init=next(n for n in old_capture.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        self.assertEqual(ast.dump(old_init),ast.dump(init))

    def test_real_constructor_routes_exact25_buffers_and_retains_pool_owner(self):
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
        self.assertEqual(len(allocations),25);self.assertTrue(all(pool is pools[0] for pool,value in allocations))
        self.assertEqual(sum(math.prod(v.shape)*(2 if v.dtype=='bf16' else 8) for pool,v in allocations),116888)


if __name__=='__main__':unittest.main()
