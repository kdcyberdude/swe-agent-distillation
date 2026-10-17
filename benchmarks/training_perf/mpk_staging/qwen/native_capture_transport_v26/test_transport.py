"""CPU AST/argv byte-budget fixtures; no container or real ZMQ/API invocation."""
import ast,importlib.util,json,os,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from transport import budget,generated,IPC_BASE,validate_spec
NATIVE=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/vllm/utils/network_utils.py')
class Tests(unittest.TestCase):
 def test_exact_native_generator_short_budget(self):
  from uuid import UUID
  address=generated(NATIVE.read_text(),uuid_factory=lambda:UUID('ffffffff-ffff-4fff-bfff-ffffffffffff'));self.assertEqual(address,'ipc:///out/generation/ipc/ffffffff-ffff-4fff-bfff-ffffffffffff');self.assertEqual(budget(address),56)
 def test_failed_V22_prefix_reproduces_budget_failure(self):
  old='/alex/gemma_swe_artifacts/adk_inference_20m_20261016/qwen_native_postconv_capture_v22/generation/ipc'
  with self.assertRaisesRegex(ValueError,'byte budget'):budget(generated(NATIVE.read_text(),old))
 def test_UTF8_bytes_and_null_guard(self):
  with self.assertRaises(ValueError):budget('ipc:///'+('é'*54))
  with self.assertRaises(ValueError):budget('ipc:///out/\0bad')
 def test_short_alias_is_same_actual_file_fixture(self):
  with tempfile.TemporaryDirectory(prefix='v26_SYNTHETIC_',dir='/alex/gemma_swe_artifacts/adk_inference_20m_20261016') as d:
   root=Path(d);alias=root/'short';alias.symlink_to(root,target_is_directory=True);p=root/'proof';p.write_bytes(b'CPU fixture')
   self.assertTrue(os.path.samefile(alias/'proof',p))
 def test_AST_transport_only(self):
  p=Path(__file__).with_name('prepare.py');ast.parse(p.read_text())
  self.assertNotIn('torch',sys.modules);self.assertNotIn('vllm',sys.modules)
if __name__=='__main__':unittest.main()
