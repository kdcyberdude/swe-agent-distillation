"""Cheap CPU source/lifecycle contracts; no CUDA imports or simulated inference."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
HERE=Path(__file__).resolve().parent
class Ownership(unittest.TestCase):
    def test_only_generated_cuda_allocations_registered(self):
        text=(HERE/'patched/src/kernel/runtime.cc').read_text()
        self.assertEqual(text.count('generated_owned_cuda_allocations.push_back'),2)
        for kind in ('CUDAMallocTensor','ShuffledTorchTensor'):
            body=text.split('case IODesc::'+kind+': {',1)[1].split('        break;',1)[0]
            self.assertIn('cudaMalloc',body);self.assertIn('generated_owned_cuda_allocations.push_back',body)
        for kind in ('TorchTensor','FusedTorchTensor','NVSHMEMMallocTensor'):
            body=text.split('case IODesc::'+kind+': {',1)[1].split('        break;',1)[0]
            self.assertNotIn('generated_owned_cuda_allocations',body)
    def test_query_gates_all_frees_and_preserves_failed_pointer(self):
        text=(HERE/'patched/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text()
        body=text.split('extern "C" cudaError_t finalize_persistent_kernel()',1)[1]
        self.assertLess(body.index('cudaStreamQuery(global_runtime_config.worker_stream)'),body.index('cudaFree('))
        self.assertLess(body.index('cudaStreamQuery(global_runtime_config.scheduler_stream)'),body.index('cudaFree('))
        self.assertLess(body.index('cudaFree('),body.index('gpu_free('))
        self.assertLess(body.index('if (status != cudaSuccess) return status;'),body.index('generated_owned_cuda_allocations.pop_back();'))
        self.assertIn('#if defined(MODE_ONEPASS)',body)
        self.assertNotIn('model_tensors',body)
    def test_actual_python_finalize_failure_keeps_state_and_external_refs(self):
        text=(HERE/'patched/python/mirage/mpk/persistent_kernel.py').read_text();tree=ast.parse(text)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='finalize')
        namespace={};exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(HERE),'exec'),namespace)
        external=object()
        def fail():raise RuntimeError('cudaErrorNotReady')
        runtime=SimpleNamespace(__finalized__=False,_is_compiled=True,finalize_func=fail,_torch_tensor_refs=[external])
        with self.assertRaisesRegex(RuntimeError,'cudaErrorNotReady'):namespace['finalize'](runtime)
        self.assertFalse(runtime.__finalized__);self.assertIs(runtime._torch_tensor_refs[0],external)
        calls=[];runtime.finalize_func=lambda:calls.append('finalized')
        namespace['finalize'](runtime)
        self.assertTrue(runtime.__finalized__);self.assertEqual(calls,['finalized'])
        self.assertIs(runtime._torch_tensor_refs[0],external)
    def test_cpp_error_is_returned_to_python_before_success(self):
        text=(HERE/'patched/python/mirage/mpk/persistent_kernel.py').read_text()
        body=text.split('static PyObject *finalize_func',1)[1].split('static PyObject *load_i32',1)[0]
        self.assertIn('cudaError_t err = finalize_persistent_kernel();',body)
        self.assertLess(body.index('return NULL;'),body.index('Py_RETURN_NONE;'))
        self.assertIn('if self.__finalized__:\n            raise RuntimeError("cannot launch a finalized persistent kernel")',text)
if __name__=='__main__':unittest.main()
