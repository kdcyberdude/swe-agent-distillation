"""CPU original-input/ABI/passive-source guards; never imports the native worker."""
from pathlib import Path
import ast,csv,json,sys,tempfile,unittest
HERE=Path(__file__).parent;sys.path.insert(0,str(HERE))
from controller import PHYSICAL,command,read_spec,sha,compare,mtp_delta
from prepare import ART,coverage,ROOT
from selection import select_request
BUNDLE=ART/'qwen_native_capture_candidate_v14';SPEC=BUNDLE/'spec.json'
class Capture(unittest.TestCase):
 def test_actual_original_inputs_config_and_mounts(self):
  s,data=read_spec(SPEC,sha(SPEC));self.assertEqual(coverage(s),len(s['source_sha256']));self.assertEqual(data['seeds'],[42,43])
  for rows in data['requests'].values():
   self.assertEqual([r['index'] for r in rows],[11,43,75,107,139,171]);self.assertTrue(all(r['sampling']['max_tokens']==8192 for r in rows));self.assertTrue(all(set(r)=={'dataset','index','sampling','prompt_token_ids'} for r in rows))
  self.assertNotIn('torch',sys.modules);self.assertNotIn('vllm',sys.modules)
 def test_exact_six_GPU_Docker_CSV_and_resource_command(self):
  s,_=read_spec(SPEC,sha(SPEC));c=command(s,SPEC,sha(SPEC));arg=c[c.index('--gpus')+1]
  self.assertEqual(next(csv.reader([arg])),['device='+','.join(s['serving_gpu_uuids'])]);self.assertEqual(set(s['serving_gpu_uuids']),set(PHYSICAL));self.assertNotIn('GPU-de4ab831-1ea8-9d1b-1077-336952bb134c',arg)
  self.assertEqual(c[c.index('--memory')+1],'64g');self.assertIn('600s',c)
 def test_only_actual_M5_S6_selected_without_fabricating_slots(self):
  original=[[9,9,9,9,9],[10,20,30,40,50]];p=select_request([0,5,10],original,[1,3],actual_tokens=10,num_spec_decodes=2)
  self.assertEqual(p['request'],1);self.assertEqual(p['compact_state_slots'],[1,2,3,4,5]);self.assertEqual(p['compact_source_slot'],3);self.assertEqual(p['original_source_slot'],30);self.assertEqual(original[0],[9]*5)
  self.assertIsNone(select_request([0,5],[[1]*5],[1],actual_tokens=5,num_spec_decodes=1))
 def test_original_postconv_ABI_and_rank(self):
  native=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py'
  fn=next(n for n in ast.walk(ast.parse(native.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='_forward_core_decode_spec_post_conv_fused_norm')
  self.assertEqual([a.arg for a in fn.args.args],['self','mixed_qkv','b','a','output_gate','core_attn_out','attn_metadata'])
  call=next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='fused_gdn_decode_post_conv_mtp')
  self.assertEqual({k.arg for k in call.keywords},{'mixed_qkv','a','b','A_log','dt_bias','state_indices','cu_seqlens','num_accepted_tokens','state','output_gate','norm_weight','out','scale','norm_eps','output_gate_activation'})
  schema=(BUNDLE/'qwen_mtp_gdn_schema_v8.py').read_text();self.assertIn('output_gate=((5,48,128)',schema);self.assertIn('native_output=((5,48,128)',schema)
 def test_passive_FP8_calls_original_before_copy_and_returns_original(self):
  tree=ast.parse((BUNDLE/'worker.py').read_text());fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='observe_fp8')
  calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='original_fp8'];self.assertEqual(len(calls),1)
  self.assertIsInstance(fn.body[0],ast.Assign);self.assertTrue(all(isinstance(n.value,ast.Name) and n.value.id=='result' for n in ast.walk(fn) if isinstance(n,ast.Return)))
  controller=ast.parse((BUNDLE/'controller.py').read_text());generate=next(n for n in ast.walk(controller) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='generate')
  self.assertNotIn('references',ast.unparse(generate));self.assertIn('prompt_token_ids',ast.unparse(generate));self.assertIn('SamplingParams(**r[',ast.unparse(generate))
 def test_strict_native_reference_and_unchanged_natural_stopping(self):
  row={'token_ids':[1,2],'text':'native raw','finish_reason':'stop','stop_reason':None};historical={'token_ids':[1,2],'raw_text':'native raw','finish_reason':'stop'}
  compare(row,historical,True);compare(row,row)
  with self.assertRaises(ValueError):compare(dict(row,token_ids=[1,3]),historical,True)
  with self.assertRaises(ValueError):compare(dict(row,stop_reason=2),row)
 def test_actual_four_position_MTP_counter_contract(self):
  rows=[{'name':'vllm:spec_decode_num_draft_tokens','value':4},{'name':'vllm:spec_decode_num_accepted_tokens','value':3},{'name':'vllm:spec_decode_num_drafts','value':1},{'name':'vllm:spec_decode_num_accepted_tokens_per_pos','values':[1,1,1,0]}]
  self.assertEqual(mtp_delta([],rows)['accepted_fraction'],.75)
  with self.assertRaises(ValueError):mtp_delta([],rows[:-1])
if __name__=='__main__':unittest.main()
