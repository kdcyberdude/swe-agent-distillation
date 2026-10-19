import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from prepare_spec import draft,freeze,UUID,ROOT
import screen
class AdmissionTests(unittest.TestCase):
    def test_draft_is_gpu1_bounded_and_never_runs(self):
        s=draft();self.assertEqual(s['GPU_uuid'],UUID);self.assertEqual(s['resources']['timeout_seconds'],300)
        self.assertEqual(ROOT,Path('/home/kd/Desktop/proj/gemma_swe'))
        with self.assertRaisesRegex(ValueError,'Draft'):screen.run(s,Path('/unused'))
        self.assertNotIn('torch',sys.modules)
    def test_incomplete_stage_cannot_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)/'runtime.json';g=Path(d)/'gate.json';r.write_text('{}');g.write_text('{}')
            with self.assertRaisesRegex(ValueError,'incomplete'):freeze(r,g)
    def test_unchanged_strict_numeric_gates(self):
        self.assertTrue(screen.errors([1.,2.],[1.,2.])['passed'])
        self.assertFalse(screen.errors([1.5,2.],[1.,2.])['passed'])
        with self.assertRaises(ValueError):screen.errors([float('nan')],[1.])
    def test_actual_two_task_trace_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.csv';p.write_text('task_type_id,task_type_name,duration_ns\n126,TASK_GEMMA31B_ORIGINAL_QAT_TILE,1\n126,TASK_GEMMA31B_ORIGINAL_QAT_TILE,2\n')
            self.assertEqual(screen.trace_gate(p)['Task126_events'],2)
            p.write_text(p.read_text()+'126,TASK_GEMMA31B_ORIGINAL_QAT_TILE,3\n')
            with self.assertRaises(ValueError):screen.trace_gate(p)
    def test_source_uses_real_bundle_completion_stream(self):
        source=(Path(__file__).parent/'screen.py').read_text()
        self.assertIn('bundle.run_onepass()',source);self.assertNotIn('runtime();',source)
        self.assertIn("role']!='qat-two-tile'",source)
if __name__=='__main__':unittest.main()
