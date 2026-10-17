"""Exercise actual pinned Torch launcher generation with CPU metadata fixtures.

The fixture kernel never launches or initializes CUDA. The actual Torch methods
construct real Python launchers with store_cubin disabled, reproducing V34's API.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

from identity import loaded_launcher_identity


def run(cache):
    import torch
    calls = []
    def tripwire(name):
        def forbidden(*args, **kwargs):
            calls.append(name); raise RuntimeError('CPU launcher check attempted CUDA access: ' + name)
        return forbidden
    for name in ('init', '_lazy_init', 'current_device', 'get_device_capability', 'get_device_properties', 'set_device'):
        setattr(torch.cuda, name, tripwire(name))
    torch.cuda.is_available = lambda: False; torch.cuda.device_count = lambda: 0
    from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult, TritonCompileResult
    from torch._inductor.runtime.static_triton_launcher import StaticallyLaunchedCudaKernel
    from torch._inductor.runtime.runtime_utils import triton_hash_to_path_key
    from torch._inductor.runtime import triton_heuristics, static_triton_launcher, runtime_utils
    import triton
    manifest = json.loads((cache / 'manifest.json').read_text())
    original = next(r for r in manifest['files'] if r['relative'].endswith('/triton_red_fused_add_rms_norm_0.cubin'))
    path = cache / original['relative']; raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != original['sha256']: raise ValueError('Closed native binary changed')
    os.environ['TRITON_CACHE_DIR'] = str(cache / 'cache/TRITON_CACHE_DIR')
    cache_key = path.parent.name
    native_hash = base64.b32decode(cache_key + '=' * ((-len(cache_key)) % 8)).hex()
    if triton_hash_to_path_key(native_hash) != cache_key: raise ValueError('Actual native compiler hash/path mapping differs')
    fixture_loads = []
    class Kernel:
        arg_names = ['x', 'y', 'xnumel', 'XBLOCK']
        declared_constexprs = [3]
        full_constexprs = [3]
        n_regs = 16; n_spills = 0; shared = 0
        num_warps = 4; num_ctas = 1; cluster_dims = (1, 1, 1)
        launch_enter_hook = None; launch_exit_hook = None
        def __init__(self):
            self.hash = native_hash; self.cubin_path = str(path); self.name = path.stem
            self.asm = {'cubin': raw}; self.function = 17; self.run_calls = 0
            self.src = NS(fn=NS(arg_names=self.arg_names, constexprs=[3],
                params=[NS(num=i, is_constexpr=i==3) for i in range(4)]))
            self.metadata = NS(shared=0, num_ctas=1, cluster_dims=(1,1,1), name='native_fixture')
            self.packed_metadata = ()
        def _init_handles(self): pass  # CPU metadata fixture, never a CUDA handle.
        def load_kernel(self, device): pass  # Same fixture boundary for static API.
        def run(self, *args, **kwargs): self.run_calls += 1; raise AssertionError('Native kernel must not run')
    results = []
    for cls in (TritonCompileResult, StaticTritonCompileResult):
        kernel = Kernel(); config = triton.Config({'XBLOCK': 128}, num_warps=4, num_stages=1)
        if cls is StaticTritonCompileResult:
            # Actual installed Python class and actual load_kernel body. Its
            # C loader is a CPU fixture; there is no driver/kernel invocation.
            actual = StaticallyLaunchedCudaKernel.__new__(StaticallyLaunchedCudaKernel)
            actual.__dict__.update(kernel.__dict__)
            actual.arg_names = kernel.arg_names; actual.declared_constexprs = kernel.declared_constexprs
            actual.full_constexprs = kernel.full_constexprs; actual.shared = 0
            actual.n_regs = 16; actual.n_spills = 0; actual.function = None; actual.module = None
            actual.cubin_raw = raw; actual.run_calls = 0
            def load_fixture(path, name, shared, device):
                fixture_loads.append(dict(path=path, name=name, device=device)); return (17, 18, 16, 0)
            actual.C_impl = NS(_load_kernel=load_fixture, _unload_kernel=lambda module: None)
            kernel = actual
        meta = dict(signature={'x':'*bf16','y':'*bf16','xnumel':'i32'}, constants={'XBLOCK':128}, device=0, device_type='cuda')
        inductor = dict(grid_type='Grid1D', store_cubin=False, kernel_name='native_fixture')
        compiled = cls(kernel, config, meta, inductor)
        launcher = compiled.make_launcher()
        if hasattr(launcher, 'bin'): raise ValueError('Fixture must reproduce the no-launcher.bin API')
        if cls is StaticTritonCompileResult and (kernel.cubin_path is not None or kernel.cubin_raw is not None or kernel.function != 18):
            raise ValueError('Actual installed static load did not produce the expected post-load state')
        # Any subsequent reload, compilation or launch during observation fails.
        kernel._init_handles = tripwire('kernel._init_handles'); kernel.load_kernel = tripwire('kernel.load_kernel')
        tuner = NS(launchers=[launcher], _cached_launcher=launcher, compile_results=[compiled], triton_meta=meta, inductor_meta=inductor)
        identity = loaded_launcher_identity(tuner)
        if identity['native_cubin_sha256'] != original['sha256'] or kernel.run_calls:
            raise ValueError('Wrong original binary or accidental execution')
        if cls is StaticTritonCompileResult and (kernel.cubin_path is not None or not identity['native_static_cache_path_recovered']):
            raise ValueError('Post-load identity must recover the path without mutating the live kernel')
        negative_guards = []
        tuner.compile_results = []
        try: loaded_launcher_identity(tuner)
        except ValueError: negative_guards.append('missing winning compile result')
        else: raise ValueError('Missing winning compile result accepted')
        tuner.compile_results = [NS(config=config, kernel=Kernel())]
        try: loaded_launcher_identity(tuner)
        except ValueError: negative_guards.append('different kernel in winning compile result')
        else: raise ValueError('Foreign native kernel accepted')
        tuner.compile_results = [compiled, compiled]
        try: loaded_launcher_identity(tuner)
        except ValueError: negative_guards.append('ambiguous winning compile result')
        else: raise ValueError('Ambiguous native kernel accepted')
        tuner.compile_results = [compiled]
        if cls is StaticTritonCompileResult:
            kernel.cubin_path = '/out/foreign_binary.cubin'
            try: loaded_launcher_identity(tuner)
            except ValueError: negative_guards.append('static binary outside private cache')
            else: raise ValueError('Foreign static cache path accepted')
            kernel.close()
        results.append(dict(actual_Torch_method=cls.__name__ + '.make_launcher', native_launcher_is_real_function=callable(launcher),
            launcher_bin_absent=True, identity=identity, negative_guards=negative_guards))
    if calls or torch.cuda.is_initialized(): raise ValueError('Unexpected CUDA work')
    return dict(passed=True, actual_Torch_launcher_cases=2, actual_static_load_body=True, fixture_C_loader_calls=fixture_loads,
        image_source_sha256={module.__file__:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() for module in (triton_heuristics,static_triton_launcher,runtime_utils)},
        store_cubin=False, CUDA_calls=0, kernel_launches=0,
        actual_compiled_kernel_or_GPU_used=False, scope='Actual pinned Torch launcher-generation API with CPU metadata fixture and original cache binary bytes; not a real loaded GPU kernel or native335 proof', results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--cache', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try: report = run(args.cache)
    except Exception as error:
        report = dict(passed=False, error_type=type(error).__name__, error=str(error))
        import traceback; traceback.print_exc()
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report)); raise SystemExit(0 if report['passed'] else 1)
