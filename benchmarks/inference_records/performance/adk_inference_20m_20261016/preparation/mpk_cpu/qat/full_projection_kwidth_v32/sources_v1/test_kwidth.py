"""Actual header/native planner + actual patched Python guard AST, CPU only."""
import ast,unittest
from types import SimpleNamespace
import metadata,prepare_patch
class AtSpan(Exception):pass
class StopSelf:
 target_cc=120
 def _gemma31b_native_span(self,*args):raise AtSpan('passed exact guard/planner before graph mutation')
def method():
 text=next(b for name,a,b in prepare_patch.patched() if name.endswith('.py'));tree=ast.parse(text);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel');f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='gemma31b_native_CTA_layer');env={'bfloat16':'BF16','int32':'I32','float32':'FP32'};exec(compile(ast.Module(body=[f],type_ignores=[]),'actual_patched_stage9_method','exec'),env);return env[f.name]
class Widths(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.fn=staticmethod(method())
 def test_all60_actual_original128(self):
  kinds={8192:0,16384:0}
  for layer in range(60):
   d,p=metadata.prepare(layer,170);kinds[d['K']]+=1;cfg=p['config'];self.assertEqual((cfg['threads'],cfg['thread_N'],cfg['thread_K']),(128,64,128));self.assertEqual(d['native_B_shape'],[d['K']//16,10752]);self.assertEqual(d['native_scale_shape'],[d['K']//32,5376]);self.assertTrue(all(len(t['chunks'])<=3 for t in p['tasks']))
  self.assertEqual(kinds,{8192:50,16384:10})
 def test_all60_actual128SM_native256_rejected(self):
  for layer in range(60):
   with self.assertRaisesRegex(NotImplementedError,'Native-selected256'):metadata.prepare(layer,128)
 def invoke(self,n,k,sms=170,tn=64,tk=128,count=1,cta=0):
  return self.fn(StopSelf(),object(),object(),object(),object(),[object()]*count,[n,k,sms,101376,cta,tn,tk,count])
 def test_actual_new_Python_method_reaches_span_for_both_widths(self):
  for layer in (0,5):
   d,p=metadata.prepare(layer,170);t=p['tasks'][0]
   with self.assertRaises(AtSpan):self.invoke(d['N'],d['K'],count=len(t['chunks']),cta=t['virtual_CTA'])
 def test_native256_not_forced_and_wrong_shapes_reject_before_span(self):
  for n,k,sms,tn in [(5376,8192,128,128),(5376,16384,128,128),(1024,8192,170,64),(5376,8320,170,64),(5376,16383,170,64)]:
   with self.assertRaises(ValueError):self.invoke(n,k,sms,tn)
 def test_old_original_K_unchanged(self):
  with self.assertRaises(AtSpan):self.invoke(5376,21504)
 def test_patch_only_two_admission_predicates(self):
  for name,old,new in prepare_patch.patched():
   before,after=prepare_patch.CHANGES[name];self.assertEqual(new.replace(after,before),old)
  cpp=next(b for name,a,b in prepare_patch.patched() if name.endswith('.cc'));self.assertIn('require(threads==128',cpp);self.assertIn('chunks.size()/2<=3',cpp);self.assertIn('task_desc->task_metadata.task_offset',cpp)
if __name__=='__main__':unittest.main()
