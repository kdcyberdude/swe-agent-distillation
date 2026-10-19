"""Read the winning native compile result; never initialize/launch its kernel."""
import hashlib
import os
from pathlib import Path


def loaded_launcher_identity(autotuner):
    if len(autotuner.launchers) != 1 or autotuner._cached_launcher is None:
        raise ValueError('Already-converged and warmed original launcher required')
    launcher = autotuner.launchers[0]
    winners = [r for r in autotuner.compile_results if r.config is launcher.config]
    if len(winners) != 1:
        raise ValueError('Actual launcher must bind one existing winning compile result')
    kernel = winners[0].kernel
    scope = launcher.__globals__
    if scope.get('bin') is kernel:
        # TritonCompileResult.make_launcher always keeps bin in its private
        # globals; launcher.bin is attached only when store_cubin is enabled.
        binary = kernel.asm['cubin']
        kind = 'TritonCompileResult'
    elif getattr(launcher, '_is_static', False) and getattr(scope.get('runner'), '__self__', None) is kernel:
        # StaticTritonCompileResult binds kernel.run and retains cubin_path.
        # Reading the already-loaded file does not call load_kernel/run.
        path = Path(kernel.cubin_path)
        root = Path(os.environ['TRITON_CACHE_DIR']).resolve()
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Static native binary must belong to the private compiler cache')
        binary = path.read_bytes()
        kind = 'StaticTritonCompileResult'
    else:
        raise ValueError('Actual native launcher/kernel binding is unproven')
    if not isinstance(binary, bytes) or not binary:
        raise ValueError('Original native binary bytes required')
    config = launcher.config
    return dict(native_cubin_sha256=hashlib.sha256(binary).hexdigest(), native_cubin_bytes=len(binary),
        native_signature=[(str(k), str(v)) for k, v in autotuner.triton_meta['signature'].items()],
        native_name=autotuner.inductor_meta['kernel_name'], native_compile_result=kind,
        native_launch_config=dict(kwargs={str(k): v for k, v in config.kwargs.items()}, num_warps=config.num_warps, num_stages=config.num_stages),
        original_run_method_unchanged=True, CUDA_calls=0, compiler_calls=0)
