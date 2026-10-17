"""CPU metadata tests only. No tensor allocation, CUDA import or fake inference."""
import importlib.util,sys,unittest,types,json
from pathlib import Path
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('bridge',HERE/'bridge.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
ROOT=HERE.parents[3]
class MetadataTensor:
 def __init__(self,shape,base,size=None,dtype='torch.bfloat16',offset=0):
  self.shape=shape;self.dtype=dtype;self.device=types.SimpleNamespace(type='cuda',index=0);self.base=base;self.offset=offset;self.es=2 if dtype=='torch.bfloat16' else 8
  self.size=size if size is not None else self.es*max(1,__import__('math').prod(shape));self.strides=(shape[1],1) if len(shape)==2 else ((1,) if shape else ())
 def untyped_storage(self):return types.SimpleNamespace(data_ptr=lambda:self.base,nbytes=lambda:self.size)
 def storage_offset(self):return self.offset//self.es
 def element_size(self):return self.es
 def data_ptr(self):return self.base+self.offset
 def stride(self):return self.strides
class BridgeTests(unittest.TestCase):
 def config(self):return json.loads((ROOT/'models/gemma-4-E2B-it/config.json').read_text())['text_config']['layer_types']
 def export(self,p=1024):
  owners={}
  for i in range(15):
   d=512 if i%5==4 else 256;start=0 if d==512 else max(0,p-512);addr=0x100000000+i*0x10000000
   owners[i]={'k':MetadataTensor((32768,d),addr),'v':MetadataTensor((32768,d),addr+0x4000000),'head_dim':d,'valid_start':start,'valid_stop':p,'position':p,'source_seq_len':p,'source_backend':m.BACKEND,'native_cache_shape':(4096,1,16,2*d),'native_cache_stride':(16*2*d,16*2*d,2*d,1),'block_table_pages':tuple(t//16 for t in range(start,p)),'producer_event':object()}
  return dict(uuid='GPU-cpu-metadata-fixture',device_index=0,batch_size=1,prompt_token_ids=(7,)*p,prompt_length=p,first_token_id=8,owners=owners,model_tensors={'normalizer':MetadataTensor((1,),0x10000)},rope={'sliding_attention':MetadataTensor((32768,256),0x10000000),'full_attention':MetadataTensor((32768,512),0x20000000)})
 def bridge(self,export=None,cap=512):return m.E2BBridge(export or self.export(),self.config(),'GPU-cpu-metadata-fixture','epoch1',cap,(1,106,50))
 def test_actual_native_source_geometry_and_binding(self):
  b=self.bridge();self.assertEqual(b.position,1024);self.assertEqual(b.valid_ranges[0],(512,1024));self.assertEqual(b.valid_ranges[4],(0,1024));self.assertEqual(m.owner_for(34,self.config()),14)
 def test_actual_pointer_alias_different_symbolic_roots(self):
  e=self.export();e['owners'][1]['k']=e['owners'][0]['k']
  with self.assertRaises(ValueError):self.bridge(e)
 def test_root_capacity_and_pointer_consistency(self):
  t=MetadataTensor((32768,256),0x100000,size=512)
  with self.assertRaises(ValueError):m.inspect_tensor('undersized',t,True)
  t=MetadataTensor((1,),0x100000,offset=1)
  with self.assertRaises(ValueError):m.inspect_tensor('unaligned',t,True)
 def test_missing_copy_event_and_cross_device_fail(self):
  e=self.export();del e['owners'][0]['producer_event']
  with self.assertRaises(ValueError):self.bridge(e)
  e=self.export();e['owners'][0]['k'].device.index=1
  with self.assertRaises(ValueError):self.bridge(e)
 def test_cancel_resume_prefix_lifecycle_without_generation(self):
  b=self.bridge();tokens=b.prompt+b.generated;plan=b.prefix_reuse(tokens);self.assertEqual(plan['cached_tokens'],1024);self.assertEqual(plan['pending_token'],8)
  digest=b.suspend()
  with self.assertRaises(ValueError):b.resume('wrong',tokens)
  b.resume('epoch1',tokens);self.assertEqual(b.state,'ready')
  with self.assertRaises(NotImplementedError):b.grow_tool_history([9])
  b.cancel()
  with self.assertRaises(RuntimeError):b.resume('epoch1',tokens)
 def test_original_eos50_and_context_cap(self):
  e=self.export();e['first_token_id']=50;b=self.bridge(e);self.assertEqual(b.state,'finished')
  with self.assertRaises(ValueError):m.E2BBridge(e,self.config(),e['uuid'],'e',512,(1,106))
  with self.assertRaises(ValueError):self.bridge(self.export(32767),cap=2)
 def test_b1_only_and_copied_window_validity(self):
  e=self.export();e['batch_size']=2
  with self.assertRaises(ValueError):self.bridge(e)
  e=self.export();e['owners'][0]['valid_start']=0
  with self.assertRaises(ValueError):self.bridge(e)
if __name__=='__main__':unittest.main()
