"""Compile the fixed native coloring wrapper for SM89/120 without GPU sensing."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--layout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepared = json.loads((args.sources/'result.json').read_text())
    layout = json.loads((args.layout/'result.json').read_text())
    assert prepared['passed'] and layout['passed'] and layout['unique_addresses_eight_heads'] == 131072
    assert prepared['packages']['flash']['revision'] == '6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15'
    assert prepared['packages']['cutlass']['revision'] == 'da5e086dab31d63815acafdac9a9c5893b1c69e2'
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES='', CUDA_HOME='/usr/local/cuda',
        TORCH_CUDA_ARCH_LIST='8.9;12.0', MAX_JOBS='1',
        TORCH_EXTENSIONS_DIR=str(args.output/'extensions'))
    import torch
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert not torch.cuda.is_initialized()
    # cpp_extension otherwise probes availability while finding CUDA_HOME.
    torch.cuda.is_available = lambda: False
    def denied(*args, **kwargs):
        raise AssertionError('CPU build attempted GPU sensing')
    for name in ('device_count', 'get_device_capability', 'get_device_properties', 'current_device'):
        setattr(torch.cuda, name, denied)
    from torch.utils.cpp_extension import load
    here = Path(__file__).parent
    sources = [here/'small_sft_flash_coloring_binding.cpp', here/'small_sft_flash_coloring.cu']
    flags = ['-O3', '--expt-relaxed-constexpr', '--expt-extended-lambda',
        '-DFLASH_NAMESPACE=small_sft_colored_flash', '-DFLASHATTENTION_DISABLE_ALIBI',
        '-DFLASHATTENTION_DISABLE_SOFTCAP', '-DUNFUSE_FMA',
        '-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1', '-DCUTLASS_ENABLE_SM90_EXTENDED_MMA_SHAPES=1',
        '-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED',
        '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__',
        '-U__CUDA_NO_HALF2_OPERATORS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__',
        '--ptxas-options=-v']
    module = load(name='small_sft_flash_coloring_ext', sources=[str(p) for p in sources],
        extra_include_paths=[str(args.sources/'flash/csrc/flash_attn/src'),
                             str(args.sources/'cutlass/include')],
        extra_cflags=['-O2'], extra_cuda_cflags=flags, verbose=True)
    assert not torch.cuda.is_initialized()
    library = Path(module.__file__)
    assert library.resolve().is_relative_to(args.output.resolve())
    assert sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file()) < 256*2**20
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,
        library=str(library), library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        cuda_flags=flags, architectures=['sm89', 'sm120'], CUDA_initialized=False,
        scope='CPU compilation and import only, with GPU sensing denied and explicit targets. '
              'Native body unchanged; 18 ordered launch phases use one dQ workspace. '
              'No numerical, actual repeatability, performance or MFU qualification.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
