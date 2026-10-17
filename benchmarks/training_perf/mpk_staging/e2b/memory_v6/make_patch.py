"""Emit isolated ONEPASS scratch-ownership patch; never edit stage sources."""
import difflib,hashlib,json
from pathlib import Path
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source')
OUT=Path(__file__).resolve().parent
paths=['src/kernel/runtime.cc','include/mirage/persistent_kernel/persistent_kernel.cuh','python/mirage/mpk/persistent_kernel.py']
original={p:(BASE/p).read_text() for p in paths};changed=dict(original)
p=paths[0];s=changed[p]
needle='        code.e("CUDA_CHECK(cudaMalloc(&$, $));", desc.name, size);'
assert s.count(needle)==2
s=s.replace(needle,needle+'\n        code.e("#ifdef MODE_ONEPASS");\n        code.e("generated_owned_cuda_allocations.push_back($);", desc.name);\n        code.e("#endif");')
changed[p]=s
p=paths[1];s=changed[p]
needle='static RuntimeConfig global_runtime_config;'
s=s.replace(needle,needle+'''
#if defined(MODE_ONEPASS)
// Only generated cudaMalloc/reshuffle buffers are owned here. Attached Torch
// tensors (original model weights, KV, controls, outputs) are never registered.
static std::vector<void *> generated_owned_cuda_allocations;
#endif''')
needle='extern "C" void finalize_persistent_kernel() {'
assert s.count(needle)==1
s=s.replace(needle,'''extern "C" cudaError_t finalize_persistent_kernel() {
#if defined(MODE_ONEPASS)
  // Never free task pointers or scratch while a persistent graph is running.
  // Nonblocking queries fail closed; caller must explicitly complete its work.
  if (global_runtime_config.split_worker_scheduler) {
    cudaError_t worker_status =
        cudaStreamQuery(global_runtime_config.worker_stream);
    if (worker_status != cudaSuccess) return worker_status;
    cudaError_t scheduler_status =
        cudaStreamQuery(global_runtime_config.scheduler_stream);
    if (scheduler_status != cudaSuccess) return scheduler_status;
  }
  // The nonsplit launch synchronizes the device before returning. All generated
  // allocations are local to this module; never free external model pointers.
  while (!generated_owned_cuda_allocations.empty()) {
    cudaError_t status = cudaFree(generated_owned_cuda_allocations.back());
    if (status != cudaSuccess) return status;
    generated_owned_cuda_allocations.pop_back();
  }
#endif''')
needle='  cudaStreamDestroy(global_runtime_config.scheduler_stream);\n}'
assert s.count(needle)==1
s=s.replace(needle,'  cudaStreamDestroy(global_runtime_config.scheduler_stream);\n  return cudaSuccess;\n}')
changed[p]=s
p=paths[2];s=changed[p]
needle='''  finalize_persistent_kernel();

  Py_RETURN_NONE;'''
assert s.count(needle)==1
s=s.replace(needle,'''  cudaError_t err = finalize_persistent_kernel();
  if (err != cudaSuccess) {
    PyErr_Format(PyExc_RuntimeError,
                 "cannot finalize persistent kernel: %s (complete outstanding work first)",
                 cudaGetErrorString(err));
    return NULL;
  }
  Py_RETURN_NONE;''')
needle='    def __call__(self, **kwargs):\n        stream = kwargs.get("default_stream", None)'
assert s.count(needle)==1
s=s.replace(needle,'    def __call__(self, **kwargs):\n        if self.__finalized__:\n            raise RuntimeError("cannot launch a finalized persistent kernel")\n        stream = kwargs.get("default_stream", None)')
changed[p]=s
patch=''.join(''.join(difflib.unified_diff(original[p].splitlines(True),changed[p].splitlines(True),fromfile='a/'+p,tofile='b/'+p)) for p in paths)
(OUT/'onepass_scratch_ownership.patch').write_text(patch)
(OUT/'source_pins.json').write_text(json.dumps({p:hashlib.sha256(original[p].encode()).hexdigest() for p in paths},indent=2)+'\n')
for p in paths:
 dest=OUT/'patched'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(changed[p])
print(hashlib.sha256(patch.encode()).hexdigest())
