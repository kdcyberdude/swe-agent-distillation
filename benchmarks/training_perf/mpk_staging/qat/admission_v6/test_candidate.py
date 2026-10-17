"""Actual frozen source/input/schema and synthetic trace-format CPU checks."""
from pathlib import Path
import copy,importlib.util,json,sys,tempfile,unittest
HERE=Path(__file__).parent;sys.path.insert(0,str(HERE));from prepare import ART,coverage,sha
BUNDLE=ART/'qat_task126_candidate_v7';SPEC=BUNDLE/'screen_spec.json'
sys.path[:0]=[str(BUNDLE),str(BUNDLE/'qat/admission_v5')]
from outer import validate,command
from runtime_factory_v1 import validate_spec
from screen import errors,trace_gate
class Candidate(unittest.TestCase):
 def test_actual_frozen_spec_and_factory(self):
  s=validate(SPEC,sha(SPEC));self.assertEqual(coverage(s),len(s['source_sha256']))
  value=validate_spec(s['runtime_spec_path'],s['runtime_spec_sha256'],environ={'ADK_MPK_ADMITTED':s['queue_label'],'CUDA_VISIBLE_DEVICES':s['GPU_uuid']})
  self.assertEqual(value['role'],'qat-two-tile');self.assertEqual((value['num_workers'],value['num_local_schedulers'],value['num_remote_schedulers']),(4,4,0));self.assertFalse(value['use_cutlass_kernel'])
  self.assertNotIn('torch',sys.modules);self.assertNotIn('mirage',sys.modules)
 def test_native_screen_bytes_preserved(self):
  for name in ['screen.py','native_control.py','bind_graph.py']:
   self.assertEqual((BUNDLE/'qat/admission_v5'/name).read_bytes(),(HERE.parent/'admission_v5'/name).read_bytes())
  native=(BUNDLE/'qat/admission_v5/native_control.py').read_text();self.assertIn('wtype=scalar_types.uint4b8',native);self.assertIn('use_fp32_reduce=True',native)
 def test_exact_budgets_and_safe_command(self):
  s=validate(SPEC,sha(SPEC));c=command(s,SPEC,sha(SPEC));self.assertEqual(c[c.index('--memory')+1],'16g');self.assertIn('300s',c);self.assertEqual(c[c.index('--gpus')+1],'device='+s['GPU_uuid']);self.assertNotIn('--privileged',c);self.assertTrue(any(v.startswith('TMPDIR='+s['run_root']) for v in c))
 def test_missing_compiler_receipt_mount_rejected(self):
  s=json.loads(SPEC.read_text());deps=[p for p in s['source_sha256'] if p.endswith('.so.d')];self.assertTrue(deps)
  s['mounts']=[m for m in s['mounts'] if m['target']!=deps[0]]
  with self.assertRaisesRegex(ValueError,'absent inside container'):coverage(s)
 def test_numerical_limits_unchanged(self):
  self.assertTrue(errors([1.0]*64,[1.0]*64)['passed']);self.assertFalse(errors([2.0]*64,[1.0]*64)['passed'])
  with self.assertRaises(ValueError):errors([float('nan')]*64,[1.0]*64)
 def test_trace_format_requires_exactly_two_positive_Task126(self):
  header='task_type_id,task_type_name,duration_ns\n';row='126,TASK_GEMMA31B_ORIGINAL_QAT_TILE,100\n'
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'CPU_FORMAT_ONLY.csv';p.write_text(header+row*2);self.assertEqual(trace_gate(p)['Task126_events'],2)
   p.write_text(header+row*3)
   with self.assertRaises(ValueError):trace_gate(p)
if __name__=='__main__':unittest.main()
