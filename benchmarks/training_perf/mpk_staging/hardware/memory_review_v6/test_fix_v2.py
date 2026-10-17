"""Actual patched lifecycle methods only; no Torch/CUDA or generated execution."""
import ast,gc,unittest,weakref
from pathlib import Path
SOURCE=Path(__file__).parent/'patched/python/mirage/mpk/persistent_kernel.py'
def actual_class():
 tree=ast.parse(SOURCE.read_text());original=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel')
 names=('__del__','finalize','wait')
 cls=ast.ClassDef(name='LifecycleOnly',bases=[],keywords=[],body=[n for n in original.body if isinstance(n,ast.FunctionDef) and n.name in names],decorator_list=[])
 namespace={'_finalization_quarantine':[]};exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(SOURCE),'exec'),namespace)
 return namespace['LifecycleOnly'],namespace['_finalization_quarantine']
class External:pass
class Lifecycle(unittest.TestCase):
 def make(self):
  C,q=actual_class();r=C();r.__finalized__=False;r._is_compiled=True;r.mode='onepass';calls=[]
  r.wait_func=lambda:calls.append('wait');r.finalize_func=lambda:calls.append('finalize')
  e=External();ref=weakref.ref(e);r._torch_tensor_refs=[e]
  return r,q,calls,ref
 def test_destructor_completes_before_free(self):
  r,q,calls,ref=self.make();del r;gc.collect();self.assertEqual(calls,['wait','finalize']);self.assertEqual(q,[]);self.assertIsNone(ref())
 def test_explicit_finalize_remains_nonblocking(self):
  r,q,calls,ref=self.make()
  def reject():raise RuntimeError('not ready')
  r.finalize_func=reject
  with self.assertRaisesRegex(RuntimeError,'not ready'):r.finalize()
  self.assertFalse(r.__finalized__);self.assertEqual(calls,[]);self.assertIsNotNone(ref())
  r.finalize_func=lambda:calls.append('finalize');r.finalize();self.assertEqual(calls,['finalize']);del r
 def test_wait_failure_keeps_runtime_and_external(self):
  r,q,calls,ref=self.make()
  def reject():raise RuntimeError('wait failed')
  r.wait_func=reject;del r;gc.collect()
  self.assertEqual(len(q),1);self.assertIsNotNone(ref());self.assertEqual(calls,[]);self.assertFalse(q[0][0].__finalized__)
 def test_finalize_failure_after_wait_keeps_external(self):
  r,q,calls,ref=self.make()
  def reject():raise RuntimeError('free failed')
  r.finalize_func=reject;del r;gc.collect();self.assertEqual(calls,['wait']);self.assertIsNotNone(ref());self.assertEqual(len(q),1)
 def test_partial_constructor_and_double_destructor(self):
  C,q=actual_class();r=C();r.__del__();self.assertEqual(q,[])
  r,q,calls,ref=self.make();r.__del__();r.__del__();self.assertEqual(calls,['wait','finalize']);del r
 def test_registry_never_owns_attached_native_tensors(self):
  root=SOURCE.parents[3];text=(root/'src/kernel/runtime.cc').read_text()
  self.assertEqual(text.count('generated_owned_cuda_allocations.push_back'),2)
  torch_case=text.split('case IODesc::TorchTensor:',1)[1].split('case IODesc::FusedTorchTensor:',1)[0]
  self.assertNotIn('generated_owned_cuda_allocations',torch_case)
if __name__=='__main__':unittest.main()
