"""CPU source/schema checks only; no CUDA/Torch or representative inference."""
from pathlib import Path
import ast,copy,hashlib,json,sys,tempfile,unittest
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
from capture_contract import validate_capture_gate,POLICY
from observer_prepare import SOURCE,PINS,prepare,_admitted
class Contracts(unittest.TestCase):
 def test_missing_actual_native_capture_fails_before_Torch(self):
  with self.assertRaisesRegex(ValueError,'capture/closed-native control gate is missing'):validate_capture_gate({'source_sha256':{}})
  import factory
  self.assertTrue(callable(factory.make_runtime))
  self.assertNotIn('torch',sys.modules);self.assertNotIn('mirage',sys.modules)
 def test_corrected_rank3_observer_sources_and_CPU_preparation(self):
  for name,digest in PINS.items():self.assertEqual(hashlib.sha256((SOURCE/name).read_bytes()).hexdigest(),digest)
  with tempfile.TemporaryDirectory() as root:
   receipt=prepare(Path(root)/'PRIVATE_CPU_COPY');self.assertEqual(receipt['worker_extension_cls'],'worker_v8.NativeMTPGDNObserver');self.assertFalse(receipt['native_capture_exists'])
  schema=(SOURCE/'qwen_mtp_gdn_schema_v8.py').read_text();self.assertIn('output_gate=((5,48,128)',schema);self.assertIn('native_output=((5,48,128)',schema)
 def test_policy_and_no_unadmitted_RPC(self):
  self.assertEqual((POLICY['reasoning_effort'],POLICY['MTP_k'],POLICY['recurrent_state_dtype'],POLICY['kv_dtype']),('xhigh',4,'torch.float32','torch.bfloat16'))
  with self.assertRaises(ValueError):_admitted({'GPU_uuids':[],'policy':POLICY})
 def test_factory_exact_role_geometry_and_operation_outputs(self):
  source=(HERE/'factory.py').read_text();ast.parse(source)
  self.assertIn("('qwen-operation-screen',)",source);self.assertIn("(w,s,spec['use_cutlass_kernel'])!=(4,4,False)",source)
  self.assertIn("'gdn_output':{'shape':[5,6144]",source);self.assertLess(source.index('validate_capture_gate(spec)'),source.index('def make_runtime('))
  self.assertIn("registry.get(128)!='TASK_QWEN_ORIGINAL_FP8_N64'",source);self.assertIn("registry.get(129)!='TASK_QWEN_ORIGINAL_GDN_MTP5'",source)
 def test_actual_adapter_unique_names_and_original_precision(self):
  source=(HERE/'adapter.py').read_text();ast.parse(source)
  self.assertIn("name=f'qwen_fp8_k{k}_{i}'",source);self.assertIn('state=torch.zeros((6,48,128,128),dtype=torch.float32',source);self.assertIn("gpu['output_gate'].view(5,6144)",source)
  self.assertNotIn('quantize(',source);self.assertLess(source.index('validate_capture_gate(bundle.spec)'),source.index('import torch'))
if __name__=='__main__':unittest.main()
