"""Explicit CPU fixture metadata/byte-layout checks; no real capture claims."""
import ast,copy,hashlib,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from adapter import pack_abgate
from contract import validate_capture_gate
from recipe import metadata_recipe

def reports():
 shapes={'mixed_qkv':([5,10240],'torch.bfloat16'),'a':([5,48],'torch.bfloat16'),'b':([5,48],'torch.bfloat16'),'output_gate':([5,48,128],'torch.bfloat16'),'native_output':([5,48,128],'torch.bfloat16'),'A_log':([48],'torch.float32'),'dt_bias':([48],'torch.bfloat16'),'norm_weight':([128],'torch.bfloat16'),'before_state':([5,48,128,128],'torch.float32'),'after_state':([5,48,128,128],'torch.float32')}
 plan={'query_tokens':5,'first':5,'last':10,'compact_slot_count':6,'reserved_null_slot':0,'original_state_slots':[9,21,33,45,57],'selected_unique_state_slots':[9,21,33,45,57],'compact_state_slots':[1,2,3,4,5],'native_accepted_count':3,'original_source_slot':33,'compact_source_slot':3}
 gdn={'plan':plan,'scale':128**-.5,'norm_eps':1e-6,'gate_activation':'silu','metadata':{k:{'shape':s,'dtype':d} for k,(s,d) in shapes.items()}}
 fp8={'original_block_size':[128,128],'native_full_shape':[5,5120],'metadata':{k:{'shape':s,'dtype':d} for k,s,d in [('a',[5,17408],'torch.float8_e4m3fn'),('weight',[64,17408],'torch.float8_e4m3fn'),('a_scale',[5,136],'torch.float32'),('weight_scale',[1,136],'torch.float32'),('native_output',[5,64],'torch.bfloat16')]}}
 return gdn,fp8
class Tests(unittest.TestCase):
 def test_SYNTHETIC_exact_state_recipe(self):
  g,f=reports();r=metadata_recipe(g,f)
  self.assertEqual(r['Task129']['control_int32'],[0,5,3,1,2,3,4,5]);self.assertEqual(r['Task129']['source_original_slot'],33);self.assertEqual(r['Task129']['active_state_rows'],[1,2,3,4,5]);self.assertFalse(r['same_invocation_claimed'])
 def test_duplicate_changed_precision_capacity_or_source_rejected(self):
  for key,value in [('original_state_slots',[9,21,21,45,57]),('compact_slot_count',7),('original_source_slot',57)]:
   g,f=reports();g['plan'][key]=value
   with self.assertRaises(ValueError):metadata_recipe(g,f)
  g,f=reports();g['metadata']['before_state']['dtype']='torch.bfloat16'
  with self.assertRaises(ValueError):metadata_recipe(g,f)
  g,f=reports();f['metadata']['weight_scale']['dtype']='torch.bfloat16'
  with self.assertRaises(ValueError):metadata_recipe(g,f)
 def test_byte_exact_rowwise_abgate_pack(self):
  a=b''.join(bytes([i])*96 for i in range(5));b=b''.join(bytes([i+10])*96 for i in range(5));z=b''.join(bytes([i+20])*12288 for i in range(5));packed=pack_abgate(a,b,z)
  for r in range(5):self.assertEqual(packed[r*12480:(r+1)*12480],a[r*96:(r+1)*96]+b[r*96:(r+1)*96]+z[r*12288:(r+1)*12288])
 def test_missing_or_failed_capture_stops_before_device_import(self):
  with self.assertRaisesRegex(ValueError,'missing'):validate_capture_gate({})
  with tempfile.TemporaryDirectory(prefix='V24_CPU_FAILED_',dir='/alex/gemma_swe_artifacts/adk_inference_20m_20261016') as d:
   p=Path(d)/'receipt.json';p.write_text(json.dumps({'finished_utc':'SYNTHETIC','exit_code':1,'timed_out':False,'label':'SYNTHETIC'}))
   spec={'native_capture_v24':{'parent_receipt':str(p),'parent_label':'SYNTHETIC'},'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()}}
   with self.assertRaisesRegex(ValueError,'successful'):validate_capture_gate(spec)
  self.assertNotIn('torch',sys.modules)
 def test_actual_stage5_ABI_and_CPU_factory_import(self):
  path=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v5/source/python/mirage/mpk/persistent_kernel.py');tree=ast.parse(path.read_text())
  methods={n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
  self.assertEqual(len(methods['qwen_original_fp8_n64_layer'].args.args)-1,5);self.assertEqual(len(methods['qwen_original_gdn_mtp5_layer'].args.args)-1,8)
  self.assertIn('(5, 6240)',ast.unparse(methods['qwen_original_gdn_mtp5_layer']))
  p=Path(__file__).with_name('factory.py');s=importlib.util.spec_from_file_location('v24_actual_factory_CPU',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
  self.assertNotIn('torch',sys.modules);self.assertNotIn('mirage',sys.modules)
 def test_no_active_state_padding_or_generic_draft(self):
  text=Path(__file__).with_name('adapter.py').read_text();ast.parse(text)
  self.assertIn('state[0].zero_();state[1:].copy_(before)',text)
  self.assertNotIn('torch.load',text);self.assertNotIn('state=torch.zeros',text)
if __name__=='__main__':unittest.main()
