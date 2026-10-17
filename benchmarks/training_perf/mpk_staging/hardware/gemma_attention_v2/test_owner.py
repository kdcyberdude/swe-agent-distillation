"""CPU ABI tests only; recording graphs are not claimed as MPK runtime."""
import ast,types,unittest
from pathlib import Path
HERE=Path(__file__).parent
class Tensor:
 def __init__(self,shape,dtype,guid):
  self.shape=shape;self.dtype=dtype;self.guid=guid;self.stride=(shape[1],1) if len(shape)==2 else (1,)
class Graph:
 def __init__(self,*args):self.tasks=[];self.inputs=[];self.mutations=0
 def new_input(self,*args):self.inputs.append(args)
 def customized(self,*args):self.mutations+=1
 def register_task(self,*args):self.tasks.append(args)
ns={'bfloat16':'BF16','int64':'INT64','TBGraph':Graph,'CyTBGraph':Graph}
exec(compile(ast.parse((HERE/'owner_builder.py').read_text()),str(HERE/'owner_builder.py'),'exec'),ns)
class OwnerTests(unittest.TestCase):
 def args(self,d):return [Tensor((1,d),'BF16',1),Tensor((1,d),'BF16',2),Tensor((1,),'INT64',3),Tensor((32768,d),'BF16',4),Tensor((32768,d),'BF16',5),d]
 def test_both_original_geometry(self):
  for d in (256,512):
   x=types.SimpleNamespace(target_cc=120,kn_graph=Graph());ns['gemma4_kv_store_layer'](x,*self.args(d));self.assertEqual(x.kn_graph.tasks[0][1:],('gemma4_kv_store',[d]));self.assertEqual(len(x.kn_graph.tasks[0][0].inputs),5)
 def test_reject_precision_shape_stride_before_mutation(self):
  for field,value in [('dtype','FP16'),('shape',(32767,256)),('stride',(257,1))]:
   a=self.args(256);setattr(a[3],field,value);x=types.SimpleNamespace(target_cc=89,kn_graph=Graph())
   with self.assertRaises(ValueError):ns['gemma4_kv_store_layer'](x,*a)
   self.assertEqual(x.kn_graph.mutations,0)
 def test_alias_rejected(self):
  a=self.args(256);a[4].guid=a[3].guid;x=types.SimpleNamespace(target_cc=89,kn_graph=Graph())
  with self.assertRaises(ValueError):ns['gemma4_kv_store_layer'](x,*a)
 def test_owner_registration_survives_ndebug(self):
  s=(HERE/'owner_registration.cc').read_text();self.assertNotIn('assert(',s);self.assertIn('TASK_GEMMA4_KV_OWNER',s);self.assertIn('require(storage(ops[3]->dtensor)!=storage(ops[4]->dtensor))',s)
 def test_compiled_callback_bytes_match_sealed_v1(self):
  self.assertEqual((HERE/'gemma4_attention.cuh').read_bytes(),(HERE.parent/'gemma_attention/gemma4_attention.cuh').read_bytes())
if __name__=='__main__':unittest.main()
