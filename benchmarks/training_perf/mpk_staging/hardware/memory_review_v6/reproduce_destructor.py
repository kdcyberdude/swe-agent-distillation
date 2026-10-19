"""Actual upstream Python lifecycle methods; no CUDA/Torch/runtime execution.

The injected callable models only the newly specified Python exception return
contract. This is an object-lifetime reproduction, not an inference executor.
"""
import ast,gc,json,sys,weakref
from pathlib import Path
SOURCE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source/python/mirage/mpk/persistent_kernel.py')
def run():
 tree=ast.parse(SOURCE.read_text());original=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel')
 methods=[n for n in original.body if isinstance(n,ast.FunctionDef) and n.name in ('__del__','finalize')]
 cls=ast.ClassDef(name='LifecycleOnly',bases=[],keywords=[],body=methods,decorator_list=[])
 module=ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[]));scope={};exec(compile(module,str(SOURCE),'exec'),scope)
 class ExternalTensorLifetime:pass
 errors=[];old=sys.unraisablehook
 sys.unraisablehook=lambda record:errors.append(str(record.exc_value))
 try:
  obj=scope['LifecycleOnly']();obj.__finalized__=False;obj._is_compiled=True
  def rejected():raise RuntimeError('cannot finalize persistent kernel: not ready')
  obj.finalize_func=rejected
  external=ExternalTensorLifetime();ref=weakref.ref(external);obj._torch_tensor_refs=[external]
  del external;assert ref() is not None
  del obj;gc.collect()
  result={'pending_finalize_exception':errors,'external_reference_survived':ref() is not None,'GPU_calls':0,'scope':'actual extracted Python destructor/finalize; lifecycle only'}
  assert errors and ref() is None,'upstream lifecycle changed; re-review required'
  return result
 finally:sys.unraisablehook=old
if __name__=='__main__':print(json.dumps(run(),indent=2))
