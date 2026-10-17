"""CPU-only real staged-method adversarial ABI tests; no device simulation."""
from pathlib import Path
import ast,types,unittest
SOURCE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_attention_v3/source/python/mirage/mpk/persistent_kernel.py')
class Tensor:
 def __init__(self,shape,dtype,guid,base=0,offset=0):
  self.shape=shape;self.dtype=dtype;self.guid=guid;self.base_guid=base;self.view_offset=offset;self.stride=(shape[1],1) if len(shape)==2 else (1,)
class G:
 def __init__(self,*a):self.mutations=0;self.tasks=[]
 def new_input(self,*a):pass
 def customized(self,*a):self.mutations+=1
 def register_task(self,*a):self.tasks.append(a)
def methods():
 t=ast.parse(SOURCE.read_text());body=[m for c in t.body if isinstance(c,ast.ClassDef) for m in c.body if isinstance(m,ast.FunctionDef) and m.name in {'_gemma4_byte_span','_gemma4_disjoint','gemma4_attention_layer','gemma4_kv_store_layer'}]
 cls=ast.ClassDef(name='Methods',bases=[],keywords=[],body=body,decorator_list=[]);ns={'TBGraph':G,'CyTBGraph':G,'bfloat16':'BF16','int64':'INT64'}
 exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(SOURCE),'exec'),ns);return ns['Methods']
class GuardTests(unittest.TestCase):
 def setUp(self):self.x=methods()();self.x.target_cc=120;self.x.kn_graph=G()
 def attention(self):return [Tensor((8,256),'BF16',1),Tensor((32768,256),'BF16',2),Tensor((32768,256),'BF16',3),Tensor((1,),'INT64',4),Tensor((8,256),'BF16',5),256,512]
 def owner(self):return [Tensor((1,256),'BF16',1),Tensor((1,256),'BF16',2),Tensor((1,),'INT64',3),Tensor((32768,256),'BF16',4),Tensor((32768,256),'BF16',5),256]
 def test_different_guid_overlapping_output_view_rejected(self):
  a=self.attention();a[4].base_guid=a[0].guid;a[4].view_offset=2
  with self.assertRaises(ValueError):self.x.gemma4_attention_layer(*a)
  self.assertEqual(self.x.kn_graph.mutations,0)
 def test_disjoint_same_root_views_accepted(self):
  a=self.attention();a[0].base_guid=100;a[4].base_guid=100;a[4].view_offset=8*256*2
  self.x.gemma4_attention_layer(*a);self.assertEqual(self.x.kn_graph.mutations,1)
 def test_owner_overlapping_and_adjacent_cache_views(self):
  a=self.owner();a[3].base_guid=100;a[4].base_guid=100;a[4].view_offset=32768*256*2-2
  with self.assertRaises(ValueError):self.x.gemma4_kv_store_layer(*a)
  a[4].view_offset+=2;self.x.gemma4_kv_store_layer(*a)
 def test_invalid_offsets_overflow_alignment_root_metadata(self):
  for offset,base in [(-2,1),(1,1),(2**63-2,1),(2,0)]:
   a=self.attention();a[4].base_guid=base;a[4].view_offset=offset
   with self.assertRaises(ValueError):self.x.gemma4_attention_layer(*a)
 def test_position_alias_and_noncontiguous_input_rejected(self):
  a=self.attention();a[3].base_guid=a[4].guid
  with self.assertRaises(ValueError):self.x.gemma4_attention_layer(*a)
  a=self.owner();a[3].stride=(257,1)
  with self.assertRaises(ValueError):self.x.gemma4_kv_store_layer(*a)
 def test_device_checks_not_removed_by_ndebug(self):
  h=(Path(__file__).parent/'gemma4_attention.cuh').read_text();self.assertNotIn('assert(p',h);self.assertNotIn('assert(blockDim',h);self.assertEqual(h.count('asm volatile("trap;"'),4)
if __name__=='__main__':unittest.main()
