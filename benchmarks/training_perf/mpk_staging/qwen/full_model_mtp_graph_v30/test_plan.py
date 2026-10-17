"""CPU header/semantic planner tests. No model/CUDA/library imports."""
import ast,importlib.util,json,sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).parent))
from state_contract import incoming,after_verification
from plan import build,memory,NATIVE
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.config,cls.headers,cls.entries,cls.graphs,cls.gaps=build()
 def test_actual_headers_original_precision_exemptions(self):
  h=self.headers
  for name,shape in [('lm_head.weight',[248320,5120]),('mtp.fc.weight',[5120,10240]),('model.language_model.layers.0.linear_attn.in_proj_a.weight',[48,5120])]:
   self.assertEqual(h.get(name)['shape'],shape);self.assertEqual(h.get(name)['dtype'],'BF16')
  self.assertEqual(h.get('model.language_model.layers.0.mlp.down_proj.weight')['dtype'],'F8_E4M3')
 def test_exact_layers_and_registered_projection_limits(self):
  self.assertEqual(self.config['text_config']['layer_types'].count('linear_attention'),48);self.assertEqual(self.config['text_config']['layer_types'].count('full_attention'),16)
  row=next(r for r in self.gaps['target_verify_M5'] if r['output'].endswith('layers.0.mlp.down'))
  self.assertEqual((row['M'],row['N'],row['K']),(5,5120,17408));self.assertTrue(row['Task128_partial_tiles_possible_after_quantizer_and_fullN_assembly']);self.assertFalse(row['registered_Task128_whole_projection_supported'])
  self.assertFalse(any(r['Task128_partial_tiles_possible_after_quantizer_and_fullN_assembly'] for r in self.gaps['main_M1']))
 def test_mtp_catchup_and_dynamic_prefill_not_four_M1_only(self):
  self.assertEqual(self.graphs['trained_MTP_firstpass_catchup_M5'].rows,5);self.assertEqual(self.graphs['trained_MTP_prefill_dynamic_M'].rows,'M')
  nodes=self.graphs['trained_MTP_later_draft_M1'].nodes;concat=next(n for n in nodes if n['op']=='concat_embedding_THEN_hidden');self.assertEqual(concat['inputs'],['mtp.embedding_norm','mtp.hidden_norm'])
 def test_incoming_count_is_previous_acceptance_not_current_verifier(self):
  slots=[9,21,33,45,57];a=incoming(slots=slots,accepted_count=2,anchor=25000,layout='DS');b=after_verification(anchor=25000,accepted_drafts=4,slots=slots,layout='DS')
  self.assertEqual(a['incoming_recurrent_source_slot'],21);self.assertFalse(a['current_verifier_acceptance_known']);self.assertEqual(b['source_for_NEXT_query'],57);self.assertEqual(b['conv_history_offset_for_NEXT_query'],4);self.assertTrue(b['DS_requires_native_fused_offset_copy'])
 def test_native_duplicates_and_32K_tail_failclosed(self):
  x=incoming(slots=[1,2,2,3,4],accepted_count=3,anchor=100,layout='SD');self.assertEqual(x['incoming_recurrent_source_slot'],2)
  self.assertFalse(incoming(slots=[1,2,3,4,5],accepted_count=1,anchor=32763,layout='SD')['supported_full_M5'])
 def test_native_PP_default_partition_and_memory_bytes(self):
  source=NATIVE/'distributed/utils.py';tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_pp_indices');ns={'envs':SimpleNamespace(VLLM_PP_LAYER_PARTITION=None),'logger':SimpleNamespace(info=lambda *a:None)};exec(compile(ast.Module(body=[node],type_ignores=[]),'native_pp_AST','exec'),ns)
  self.assertEqual([ns['get_pp_indices'](64,i,6) for i in range(6)],[(0,10),(10,21),(21,32),(32,43),(43,54),(54,64)])
  m=memory(self.config,self.headers,self.entries);self.assertEqual(m['embedding_each_bytes'],248320*5120*2);self.assertEqual(m['32K_state_KV']['1']['KV_main_16layers_BF16'],2**31);self.assertEqual(m['32K_state_KV']['1']['FP32_recurrent_state_active5plus_shared_null_per_layer'],6*48*48*128*128*4)
  self.assertNotIn('torch',sys.modules);self.assertNotIn('vllm',sys.modules)
if __name__=='__main__':unittest.main()
