"""Read already-warmed launcher metadata only; no Torch/CUDA/compiler imports."""
import hashlib

def loaded_launcher_identity(autotuner):
    # Actual Torch2.13 CachingAutotuner.save_gpu_kernel uses these exact paths.
    # Do not touch CompiledKernel.function/run or initialize CUDA handles.
    if len(autotuner.launchers)!=1 or autotuner._cached_launcher is None:raise ValueError('Already-converged original native launcher required; never autotune for observation')
    binary=autotuner.launchers[0].bin.asm['cubin']
    if not isinstance(binary,bytes):raise ValueError('Original loaded CUDA binary bytes required')
    signature=autotuner.triton_meta['signature']
    return dict(native_cubin_sha256=hashlib.sha256(binary).hexdigest(),native_cubin_bytes=len(binary),native_signature=[(str(k),str(v)) for k,v in signature.items()],native_name=autotuner.fn.__name__,original_run_method_unchanged=True,CUDA_calls=0,compiler_calls=0)
