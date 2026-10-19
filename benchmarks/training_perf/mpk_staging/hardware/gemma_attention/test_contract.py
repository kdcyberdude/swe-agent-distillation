import importlib.util
from pathlib import Path
import math,unittest,json,hashlib
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('gemma_attention_contract',HERE/'contract.py')
import sys
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
ROOT=HERE.parents[4]
class ContractTests(unittest.TestCase):
 def test_actual_checkpoint_contract_and_shared_readers(self):
  c=json.loads((ROOT/'models/gemma-4-E2B-it/config.json').read_text())['text_config']
  self.assertEqual((c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'],c['global_head_dim'],c['sliding_window'],c['num_hidden_layers']-c['num_kv_shared_layers']),(8,1,256,512,512,15))
  for i in range(15,35):self.assertEqual(m.cache_owner(i,c['layer_types']),(14 if c['layer_types'][i]=='full_attention' else 13,False))
 def test_window_endpoint_context_and_compaction_not_position_reset(self):
  s=m.Attention(256,512);f=m.Attention(512,0)
  for p,first in [(0,0),(511,0),(512,1),(24576,24065),(32767,32256)]:self.assertEqual(s.interval(p),(first,p+1));self.assertEqual(f.interval(p),(0,p+1))
  for p in [-1,32768]:
   with self.assertRaises(ValueError):s.interval(p)
 def test_scale_one_analytic_golden(self):
  a=m.Attention(256,512);q=[1.]+[0.]*255;k=[[0.]*256,[1.]+[0.]*255];v=[[0.]*256,[1.]*256]
  r=a.reference(q,k,v,1);self.assertAlmostEqual(r[0],math.e/(1+math.e),places=15)
  self.assertNotAlmostEqual(r[0],math.exp(1/16)/(1+math.exp(1/16)),places=3)
 def test_readonly_callback_and_rejected_geometry(self):
  for kw in [dict(head_dim=256,window=0),dict(head_dim=512,window=512),dict(head_dim=256,window=512,scale=.0625)]:
   with self.assertRaises(ValueError):m.Attention(**kw)
  src=(HERE/'gemma4_attention.cuh').read_text();read=src.split('// Explicit separate owner write.')[0]
  self.assertNotIn('dst_k',read);self.assertIn('void const* keys',read)
  self.assertIn('task_desc->input_ptrs[3]',m.Attention(256,512).emit())
if __name__=='__main__':unittest.main()
