"""Explicit-target offline compilation, guarded against every runtime entry."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'adapters')]
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, CompiledKernel, compile
from triton.backends.nvidia.compiler import get_ptxas
from triton.runtime.driver import driver
import persistent_MLP_input_vjp_megakernel_v2 as candidate

SOURCE = G / 'adapters/persistent_MLP_input_vjp_megakernel_v1.py'
V2 = G / 'adapters/persistent_MLP_input_vjp_megakernel_v2.py'
FIXED = {SOURCE: '8903e3c8e631a285c6328b4ccc4a2e19007ea5e10d53ef4242195fa482cc164a',
    V2: '5eadcb63f31dfc2b5d7e0da2111a940ef610aa55a404f6cafdf575eaf5c1f2d9'}
SIGNATURE = {name: '*bf16' for name in ('GateGrad', 'UpGrad', 'GateWeight', 'UpWeight', 'GateDX', 'UpDX', 'SumDX')}
SIGNATURE.update(Ready='*i32', Control='*i32')
OPTIONS = {'num_warps': 4, 'num_stages': 2}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_json(path, row):
    with Path(path).open('x') as handle:
        json.dump(row, handle, indent=2, sort_keys=True, default=lambda value: asdict(value) if is_dataclass(value) else vars(value))
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())


def forbidden(*args, **kwargs):
    raise RuntimeError('Forbidden CUDA runtime/device/loaded-handle access in offline compilation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', type=int, choices=(89, 120), required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_initialized()
    assert driver.__dict__['_active'] is driver.__dict__['_default'] is None
    for path, digest in FIXED.items(): assert sha(path) == digest
    assert candidate._persistent_pair is candidate.previous._persistent_pair
    output = args.output_root / f'sm{args.arch}'
    output.mkdir(parents=True, exist_ok=False)
    inputs = {'signature': SIGNATURE, 'specialization_attrs': {}, 'options': OPTIONS,
        'target': {'backend': 'cuda', 'arch': args.arch, 'warp_size': 32},
        'rows': [1, 1024, 575], 'M_dynamic_data_present': False,
        'source_sha256': {str(p.relative_to(R)): d for p, d in FIXED.items()},
        'script_sha256': sha(__file__), 'TRITON_CACHE_DIR': os.environ['TRITON_CACHE_DIR'],
        'torch_version': torch.__version__, 'triton_version': triton.__version__,
        'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': os.environ['OMP_NUM_THREADS'], 'MKL_NUM_THREADS': os.environ['MKL_NUM_THREADS']}
    new_json(output / 'inputs.json', inputs)
    began = time.monotonic(); cases = {}
    try:
        with ExitStack() as guards:
            guards.enter_context(patch.object(type(driver), 'active', property(forbidden)))
            guards.enter_context(patch.object(type(driver), 'default', property(forbidden)))
            guards.enter_context(patch.object(CompiledKernel, '_init_handles', forbidden))
            for name in ('_lazy_init', 'device_count', 'is_available', 'current_device', 'set_device',
                    'get_device_properties', 'get_device_capability', 'synchronize', 'mem_get_info'):
                guards.enter_context(patch.object(torch.cuda, name, forbidden))
            for m in inputs['rows']:
                folder = output / f'M{m}'; folder.mkdir()
                constants = {'M': m, 'N': 5376, 'K': 21504, 'BM': 32, 'BN': 64, 'BK': 64, 'POLL_LIMIT': 131072}
                source = ASTSource(candidate._persistent_pair, SIGNATURE, constexprs=constants, attrs={})
                started = time.monotonic()
                kernel = compile(source, target=GPUTarget('cuda', args.arch, 32), options=OPTIONS)
                assert kernel.module is kernel.function is kernel._run is None
                assert not torch.cuda.is_initialized()
                metadata = kernel.metadata._asdict()
                assert metadata['shared'] <= 99 * 1024
                artifacts = {}
                for stage, value in kernel.asm.items():
                    path = folder / ('kernel.' + stage)
                    with path.open('xb') as handle:
                        handle.write(value if isinstance(value, bytes) else value.encode()); handle.flush(); os.fsync(handle.fileno())
                    artifacts[stage] = {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}
                assert {'ttir', 'ttgir', 'llir', 'ptx', 'cubin'} <= set(artifacts)
                new_json(folder / 'metadata.json', metadata)
                cases[str(m)] = {'constants': constants, 'offline_compile_seconds': time.monotonic() - started,
                    'metadata': metadata, 'metadata_file': {'path': str(folder / 'metadata.json'), 'sha256': sha(folder / 'metadata.json')},
                    'artifacts': artifacts, 'compiled_handles_all_None': True, 'CUDA_initialized': False}
                new_json(folder / 'result.json', cases[str(m)])
                print(json.dumps({'arch': args.arch, 'M': m, 'shared': metadata['shared'], 'offline_compiled': True}), flush=True)
        assert driver.__dict__['_active'] is driver.__dict__['_default'] is None
        assert not torch.cuda.is_initialized()
        tool = Path(get_ptxas(args.arch).path)
        sources = [Path(triton.__file__).parent / name for name in
            ('compiler/compiler.py', 'compiler/code_generator.py', 'language/core.py', 'runtime/jit.py',
             'runtime/driver.py', 'backends/compiler.py', 'backends/nvidia/compiler.py')]
        report = {'kind': 'persistent_MLP_input_vjp_explicit_target_OFFLINE_compile_v1', 'status': 'pass_CPU_OFFLINE_only',
            'arch': args.arch, 'inputs': inputs, 'cases': cases,
            'elapsed_seconds': time.monotonic() - began,
            'source_and_compiler_sha256': {str(p.relative_to(R)): sha(p) for p in [*sources, Path(__file__), *FIXED]},
            'ptxas': {'path': str(tool), 'sha256': sha(tool)},
            'CUDA_initialized': False, 'Triton_driver_initialized': False, 'GPU_binary_loaded_or_run': False,
            'hardware_properties_queried': False, 'actual_runtime_qualification': False,
            'pointer_alignment_specialization_attrs': {},
            'limits': 'Explicit-target conservative offline artifacts; absent actual JIT pointer alignment/divisibility specialization, runtime binary identity/resource residency/bytes/timing unqualified.'}
        new_json(output / 'offline_result.json', report)
    except BaseException:
        new_json(output / 'offline_failure.json', {'kind': 'persistent_MLP_input_vjp_explicit_target_OFFLINE_compile_failure_v1',
            'arch': args.arch, 'completed_cases': list(cases), 'elapsed_seconds': time.monotonic() - began,
            'CUDA_initialized': torch.cuda.is_initialized(), 'GPU_binary_loaded_or_run': False,
            'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__': main()
