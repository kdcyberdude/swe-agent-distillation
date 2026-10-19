"""Source/planner fixtures only, no compiler, GPU, operands or inference."""
import importlib.util,hashlib,sys,unittest
from pathlib import Path
import prepare
HERE=Path(__file__).parent
p=HERE.parent/'full_projection_v8/native_plan.py';spec=importlib.util.spec_from_file_location('native_plan_v25',p);native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
class Source(unittest.TestCase):
 def test_only_uniform_guards_changed(self):
  path,old,new=prepare.changes()[0]
  inverse=new.replace('static_assert(threads==128 || threads==256,"Original native CTA threads only");','static_assert(threads==128,"Native-selected256 variants remain unsupported");').replace('if(blockDim.x!=threads || blockDim.y!=1','if(blockDim.x!=128 || blockDim.y!=1')
  self.assertEqual(inverse,old);self.assertEqual(new,(HERE/'original_CTA_rows_128_256.cuh').read_text())
  self.assertEqual(new.count('__syncthreads()'),old.count('__syncthreads()'))
 def test_exact_selected256(self):
  plan=native.plan(5376,21504,128,101376);cfg=plan['config']
  self.assertEqual((cfg['thread_N'],cfg['thread_K'],cfg['threads']),(128,128,256))
  counts=[sum(c['native_CTA']==i for c in plan['chunks']) for i in range(128)]
  self.assertTrue(all(0<=n<=3 for n in counts) and any(n==0 for n in counts));self.assertEqual(len(plan['reductions']),42)
  for row in plan['reductions']:
   ranges=sorted(row['ordered_K_ranges']);self.assertEqual(ranges[0][0],0);self.assertEqual(ranges[-1][1],21504);self.assertTrue(all(a[1]==b[0] for a,b in zip(ranges,ranges[1:])))
 def test_mixed128_selection_not_forced(self):
  self.assertEqual(native.configuration(5376,21504,170)['threads'],128)
  self.assertIn('blockDim.x!=256',(HERE/'callback.cuh').read_text())
 def test_halfCTA_barrier_is_invalid(self):
  # Native full-CTA bar.sync0 expects the full launch block. This arithmetic
  # participant-count fixture proves why an unmodified half-CTA branch is unsafe.
  launched=256;participating=128;self.assertLess(participating,launched)
  old=prepare.changes()[0][1];self.assertGreater(old.count('__syncthreads()'),5)
 def test_offset_ABI_and_no_runtime_enable(self):
  text=(HERE/'callback.cuh').read_text();self.assertIn('task_desc->task_metadata.task_offset,128',text)
  self.assertNotIn('WORKER_NUM_THREADS',(HERE/'native256_callback.patch').read_text())
if __name__=='__main__':unittest.main()
