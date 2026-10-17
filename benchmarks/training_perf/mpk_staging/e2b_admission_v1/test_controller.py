"""CPU exact-input/API/command gates only; no LLM, inference or Docker execution."""
from pathlib import Path
import ast,copy,importlib.util,json,sys,unittest
HERE=Path(__file__).parent;sys.path.insert(0,str(HERE))
import gates,screen
ROOT=HERE.parents[3]
INPUT=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_offline_batch85_v1/input_contract.json')
REF=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_mpk_screen_preparation_v2/reference335.json')
SEALED=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/integration_v4/sources_v1'
class ControllerTests(unittest.TestCase):
 def test_actual_original_inputs(self):
  data=json.loads(INPUT.read_text());gates.validate_public_input(data);self.assertEqual([r['index'] for r in data['requests']],[73,79,85,91,97,103])
 def test_original_configuration_rejects_changes(self):
  for key,value in [('enable_prefix_caching',True),('seed',0),('max_model_len',65536),('kv_cache_dtype','fp8'),('gpu_memory_utilization',.9)]:
   x=json.loads(INPUT.read_text());x['config'][key]=value
   with self.assertRaises(ValueError):gates.validate_public_input(x)
 def test_reused_reference_and_unavailable_metadata(self):
  ref=json.loads(REF.read_text());self.assertEqual(len(ref['token_ids']),335);self.assertFalse(ref['historical_stop_reason_recorded']);actual=dict(ref,stop_reason=106);self.assertTrue(gates.compare_native_target(actual,ref))
  actual['token_ids']=actual['token_ids'][:-1]
  with self.assertRaises(ValueError):gates.compare_native_target(actual,ref)
 def test_actual_modelagent_api_signatures(self):
  for file,name,arity in [('driver.py','run',7),('runtime_factory.py','create_factory',5)]:
   tree=ast.parse((SEALED/file).read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name);self.assertEqual(len(fn.args.args),arity)
  worker=next(n for n in ast.parse((HERE/'screen.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='worker')
  self.assertTrue(any(isinstance(n,ast.Constant) and n.value=='capture.E2BNumericalCapture' for n in ast.walk(worker)))
 def test_numerical_precedes_actual_model_candidate(self):
  text=(HERE/'screen.py').read_text()
  self.assertLess(text.index("if call==4:llm.collective_rpc('e2b_numerical_arm')"),text.index('replies=llm.generate'))
  self.assertLess(text.index('numerical_report=run_numerical'),text.index('actual_factory=create_factory'))
  self.assertIn('numerical_bundle.runtime.finalize()',text)
  prep=(HERE/'prepare_candidate.py').read_text()
  self.assertIn("('cutlass','json','z3')",prep);self.assertIn('numerical_screen.py',prep)
  self.assertIn("output.resolve()/'e2b_actual_numerical_chain'",prep)
 def test_corrected_numerical_dispatch_reference(self):
  from prepare_candidate import correct_numerical_source,PRE
  original=(PRE/'mpk_cpu/e2b/numerical_screen_v5/sources_v1/screen.py').read_text()
  actual=correct_numerical_source(original);tree=ast.parse(actual)
  gate=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='dispatch')
  assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Name) and n.value.id=='ref_staged' and any(isinstance(t,ast.Name) and t.id=='ref' for t in n.targets))
  fragment=compile(ast.fix_missing_locations(ast.Module(body=[gate,assignment],type_ignores=[])),'actual corrected reference selector','exec')
  for dispatch in ('GeluAndMul.forward_native','GeluAndMul.forward_cuda'):
   values={'dispatch':dispatch,'ref_staged':object()};exec(fragment,values);self.assertIs(values['ref'],values['ref_staged'])
  with self.assertRaises(ValueError):exec(fragment,{'dispatch':'Unknown.forward_cuda','ref_staged':object()})
 def test_actual_prior_candidate_missing_depfile_mount_rejected(self):
  from prepare_candidate import validate_mount_coverage
  prior=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_mpk_screen_candidate_v2/screen_spec.json')
  spec=json.loads(prior.read_text())
  with self.assertRaisesRegex(ValueError,'chain_sm120.so.d'):validate_mount_coverage(spec)
  depfiles=[p for p in spec['source_sha256'] if p.endswith('.so.d')]
  self.assertTrue(depfiles)
  spec['readonly_mounts']+=depfiles
  self.assertEqual(validate_mount_coverage(spec),len(spec['source_sha256']))
 def test_private_observer_only_replaces_run_onepass(self):
  from prepare_candidate import observe_factory_source
  source=(HERE.parent/'runtime_factory_v1/factory.py').read_text();changed=observe_factory_source(source)
  old=ast.parse(source);new=ast.parse(changed)
  for tree in (old,new):
   cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RuntimeBundle')
   cls.body=[n for n in cls.body if not isinstance(n,ast.FunctionDef) or n.name!='run_onepass']
  self.assertEqual(ast.dump(old),ast.dump(new))
 def test_observer_raw_metadata_format_only(self):
  import hashlib,struct
  from types import SimpleNamespace
  method=ast.parse((HERE/'raw_observer_method.txt').read_text().lstrip())
  assignment=next(n for n in ast.walk(method) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='metadata' for t in n.targets))
  raw=struct.pack('<QQ',0x123456789abcdef0,0)
  values={'raw':raw,'entries':2,'trace':Path('/tmp/CPU_FORMAT_ONLY'),'started':10,'completed':11,'hashlib':hashlib,'sha':lambda p:'CPU_FORMAT_ONLY','Path':Path,'__file__':str(HERE/'raw_observer_method.txt'),'self':SimpleNamespace(profiler_tensor=SimpleNamespace(shape=(2,)),spec={'num_workers':64,'num_local_schedulers':4,'num_remote_schedulers':0,'profiler_events_per_block':8191,'source_sha256':{}})}
  exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment],type_ignores=[])),'actual metadata format','exec'),values)
  self.assertEqual(values['metadata']['header_word'],0x123456789abcdef0);self.assertTrue(values['metadata']['timestamp_wrap_bound_passed'])
  values['completed']=10+2**32
  exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment],type_ignores=[])),'actual wrap bound','exec'),values)
  self.assertFalse(values['metadata']['timestamp_wrap_bound_passed'])
 def test_observer_first_only_after_completion(self):
  text=(HERE/'raw_observer_method.txt').read_text()
  self.assertLess(text.index('self.stream.synchronize()'),text.index('raw=self.profiler_tensor'))
  self.assertLess(text.index('if first_observation:',text.index('self.stream.synchronize()')),text.index('raw=self.profiler_tensor'))
  self.assertIn('self._raw_trace_saved=True',text);self.assertIn("astype('<u8',copy=False)",text)
 def test_docker_command_uses_uuid_and_original_image(self):
  spec={'output_dir':'/alex/gemma_swe_artifacts/adk_inference_20m_20261016/CPU_COMMAND_ONLY','bundle':'/alex/gemma_swe_artifacts/adk_inference_20m_20261016/CPU_BUNDLE_ONLY','container_name':'CPU-NOT-RUN','queue_label':'CPU-NOT-ADMITTED','python_paths':['/alex/gemma_swe_artifacts/CPU_BUNDLE_ONLY/controller'],'readonly_mounts':[str(INPUT)],'timeout_seconds':600}
  cmd=screen.build_command(spec,Path('/alex/gemma_swe_artifacts/CPU-SPEC.json'),'0'*64)
  self.assertEqual(cmd[cmd.index('--gpus')+1],'device='+gates.UUID);self.assertIn(gates.IMAGE,cmd);self.assertEqual(cmd[cmd.index('--memory')+1],'32g');self.assertNotIn('GPU-de4ab831-1ea8-9d1b-1077-336952bb134c',' '.join(cmd));self.assertIn('VLLM_ENABLE_V1_MULTIPROCESSING=0',cmd)
 def test_prefix_stop_and_speed_checks_do_not_reduce_native_cap(self):
  text=(HERE/'gates.py').read_text();self.assertIn('self.next_index>1',text);self.assertIn('len(self.step_seconds)==8',text);self.assertIn('ratio>4.0',text)
  tree=ast.parse((HERE/'screen.py').read_text());sampling=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='SamplingParams']
  self.assertEqual(len(sampling),1);self.assertEqual({k.arg:ast.literal_eval(k.value) for k in sampling[0].keywords},{'temperature':0.,'max_tokens':512,'seed':None,'logprobs':None})
  self.assertNotIn('torch',sys.modules);self.assertNotIn('vllm',sys.modules)
if __name__=='__main__':unittest.main()
