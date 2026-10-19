"""Compile a matched flat-grid control for the rejected 18-phase wrapper."""
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).parent
option = sys.argv.index('--colored-build')
colored_build = Path(sys.argv[option+1])
del sys.argv[option:option+2]
parent = json.loads((colored_build/'result.json').read_text())
assert parent['passed']


def replace(source, edits):
    changed = source
    for before, after, count in edits:
        assert changed.count(before) == count, before
        changed = changed.replace(before, after)
    inverse = changed
    for before, after, _ in reversed(edits):
        inverse = inverse.replace(after, before)
    assert inverse == source
    return changed


def make_flat(output):
    source = HERE/'small_sft_flash_coloring.cu'
    binding = HERE/'small_sft_flash_coloring_binding.cpp'
    for path in (source, binding):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == parent['source_sha256'][str(path)]
    kernel = '''__global__ void colored(__grid_constant__ const Params params, const int color) {
    const int block = 18*blockIdx.x + color;
    if (block < (params.seqlen_k + 31)/32) {
        FLASH_NAMESPACE::compute_dq_dk_dv_1colblock<Traits,
            false, false, true, false, false, true, false, false, false, true>(
                params, blockIdx.y, blockIdx.z, block);
    }
}'''
    flat_kernel = '''__global__ void colored(__grid_constant__ const Params params) {
    FLASH_NAMESPACE::compute_dq_dk_dv_seqk_parallel<Traits,
        false, false, true, false, false, true, false>(params);
}'''
    launches = '''    for (int color = 0; color < 18; ++color) {
        const dim3 blocks(((length + 31)/32 + 17 - color)/18, 1, 8);
        if (blocks.x == 0) continue;
        colored<<<blocks, Traits::kNThreads, shared, stream>>>(params, color);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }'''
    flat_launch = '''    const dim3 blocks((length + 31)/32, 1, 8);
    colored<<<blocks, Traits::kNThreads, shared, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();'''
    changed = replace(source.read_text(), [(kernel, flat_kernel, 1), (launches, flat_launch, 1),
        ('small_sft_colored_kernels', 'small_sft_flat_kernels', 3),
        ('small_sft_colored_backward', 'small_sft_flat_backward', 1)])
    (output/'flat.cu').write_text(changed)
    (output/'flat-binding.cpp').write_text(replace(binding.read_text(), [
        ('small_sft_colored_backward', 'small_sft_flat_backward', 2)]))
    (output/'generation.json').write_text(json.dumps(dict(passed=True,
        exact_source_inverse=True, colored_build=str(colored_build),
        scope='Only grid scheduling and symbol names differ. The original native seqk '
              'entry calls the same 1colblock body; fixed parameters, allocation, preprocessing, '
              'conversion, traits and compilation flags stay matched.'), indent=2)+'\n')


source = (HERE/'small_sft_flash_coloring_build.py').read_text()
source = replace(source, [
    ('    args.output.mkdir(parents=True, exist_ok=False)',
     '    args.output.mkdir(parents=True, exist_ok=False)\n    make_flat(args.output)', 1),
    ("sources = [here/'small_sft_flash_coloring_binding.cpp', here/'small_sft_flash_coloring.cu']",
     "sources = [args.output/'flat-binding.cpp', args.output/'flat.cu']", 1),
    ("name='small_sft_flash_coloring_ext'", "name='small_sft_flash_flat_ext'", 1),
    ('-DFLASH_NAMESPACE=small_sft_colored_flash', '-DFLASH_NAMESPACE=small_sft_flat_flash', 1),
    ('Native body unchanged; 18 ordered launch phases use one dQ workspace.',
     'Matched native body/parameters and one flat native grid use one dQ workspace.', 1),
])
exec(compile(source, __file__+':matched-flat-build', 'exec'), globals())
