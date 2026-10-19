"""Generate and compile bounded persistent scheduling around native dQ atomics."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).parent
option = sys.argv.index('--colored-build')
colored_build = Path(sys.argv[option+1])
del sys.argv[option:option+2]
parent = json.loads((colored_build/'result.json').read_text())
assert parent['passed']
option = sys.argv.index('--progress')
progress = Path(sys.argv[option+1])
del sys.argv[option:option+2]
proof = json.loads((progress/'result.json').read_text())
assert proof['passed'] and len(proof['proofs']) == 168
reused_binding = None
if '--reuse-binding' in sys.argv:
    option = sys.argv.index('--reuse-binding')
    binding_build = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    previous = json.loads((binding_build/'result.json').read_text())
    assert previous['passed']
    reused_binding = Path(previous['library']).parent/'ticket-binding.o'
    assert reused_binding.is_file()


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


def make_ticket(output):
    subprocess.run([sys.executable, str(HERE/'small_sft_flash_ticket_probe.py'),
                    '--inspect', '--output', str(output/'probe-inspect')],
                   check=True, timeout=15)
    source = HERE/'small_sft_flash_coloring.cu'
    binding = HERE/'small_sft_flash_coloring_binding.cpp'
    for path in (source, binding):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == parent['source_sha256'][str(path)]
    native_sources = Path(sys.argv[sys.argv.index('--sources')+1])
    native = native_sources/'flash/csrc/flash_attn/src/flash_bwd_kernel.h'
    header = native.read_text()
    atomics = '                for (int i = 0; i < size(acc_dq); ++i) { atomicAdd(&tdQgdQaccum(i), acc_dq(i)); }'
    ordered = '''                if (!small_sft_ticket_sync::before(params, bidh, m_block, n_block)) return;
                #pragma unroll
'''+atomics+'''
                small_sft_ticket_sync::after(params, bidh, m_block, n_block);'''
    # Move the original unroll pragma with its unchanged arithmetic loop.
    (output/'flash_bwd_kernel.h').write_text(replace(header, [
        ('                #pragma unroll\n'+atomics, ordered, 1)]))
    kernel = '''__global__ void colored(__grid_constant__ const Params params, const int color) {
    const int block = 18*blockIdx.x + color;
    if (block < (params.seqlen_k + 31)/32) {
        FLASH_NAMESPACE::compute_dq_dk_dv_1colblock<Traits,
            false, false, true, false, false, true, false, false, false, true>(
                params, blockIdx.y, blockIdx.z, block);
    }
}'''
    persistent = '''__global__ void colored(__grid_constant__ const Params params) {
    __shared__ int job;
    const int total = 8*((params.seqlen_k+31)/32);
    while (true) {
        if (threadIdx.x == 0) {
            job = small_sft_ticket_sync::Atomic(params.control[1])
                .load(cuda::memory_order_acquire) ? total : atomicAdd(params.control, 1);
        }
        __syncthreads();
        if (job >= total) return;
        FLASH_NAMESPACE::compute_dq_dk_dv_1colblock<Traits,
            false, false, true, false, false, true, false, false, false, true>(
                params, 0, job%8, job/8);
        __syncthreads();
    }
}'''
    launches = '''    for (int color = 0; color < 18; ++color) {
        const dim3 blocks(((length + 31)/32 + 17 - color)/18, 1, 8);
        if (blocks.x == 0) continue;
        colored<<<blocks, Traits::kNThreads, shared, stream>>>(params, color);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }'''
    launch = '''    int residents = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&residents, cudaDevAttrMultiProcessorCount, query.get_device()));
    colored<<<residents, Traits::kNThreads, shared, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();'''
    changed = replace(source.read_text(), [
        ('#include "flash_bwd_preprocess_kernel.h"',
         '#include "'+str(HERE/'small_sft_flash_ticket_sync.cuh')+'"\n#include "flash_bwd_preprocess_kernel.h"', 1),
        ('using Params = FLASH_NAMESPACE::Flash_bwd_params;', 'using Params = small_sft_ticket_sync::Params;', 1),
        ('    FLASH_NAMESPACE::compute_dot_do_o<true, Traits>(params);',
         '''    FLASH_NAMESPACE::compute_dot_do_o<true, Traits>(params);
    if (threadIdx.x == 0) {
        params.tickets[blockIdx.z*((params.seqlen_q+63)/64)+blockIdx.x] = max(0, 2*int(blockIdx.x)-16);
        if (blockIdx.x == 0 && blockIdx.z == 0) params.control[0] = params.control[1] = 0;
    }''', 1),
        ('    Params params{};', '''    auto tickets = at::empty({8, (length+63)/64}, query.options().dtype(at::kInt));
    auto control = at::empty({2}, query.options().dtype(at::kInt));
    Params params{};
    params.tickets = tickets.data_ptr<int>(); params.control = control.data_ptr<int>();''', 1),
        (kernel, persistent, 1), (launches, launch, 1),
        ('return {dq, dk, dv};', 'return {dq, dk, dv, control};', 1),
        ('small_sft_colored_kernels', 'small_sft_ticket_kernels', 3),
        ('small_sft_colored_backward', 'small_sft_ticket_backward', 1)])
    (output/'ticket.cu').write_text(changed)
    (output/'ticket-binding.cpp').write_text(replace(binding.read_text(), [
        ('small_sft_colored_backward', 'small_sft_ticket_backward', 2)]))
    if reused_binding is not None:
        previous_source = binding_build/'ticket-binding.cpp'
        assert (output/'ticket-binding.cpp').read_bytes() == previous_source.read_bytes()
        assert hashlib.sha256(previous_source.read_bytes()).hexdigest() == previous['source_sha256'][str(previous_source)]
    (output/'generation.json').write_text(json.dumps(dict(passed=True,
        exact_source_inverse=True, native_header_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
        reused_binding=None if reused_binding is None else dict(path=str(reused_binding),
            sha256=hashlib.sha256(reused_binding.read_bytes()).hexdigest(),
            reason='Byte-identical binding source, same extension symbol and pinned Torch ABI; only CUDA source changes.'),
        scope='Original native arithmetic, traits, descending m loop and dQ atomicAdd loop retained. '
              'Only before/after commit synchronization added to header. Persistent key-major queue '
              'plus per-query tickets, one normal FP32 accumulator. Fourth output control[1] is '
              'failure and MUST be checked before using gradients; no production provider.'), indent=2)+'\n')


source = (HERE/'small_sft_flash_coloring_build.py').read_text()
source = replace(source, [
    ('    args.output.mkdir(parents=True, exist_ok=False)',
     '    args.output.mkdir(parents=True, exist_ok=False)\n    make_ticket(args.output)', 1),
    ("sources = [here/'small_sft_flash_coloring_binding.cpp', here/'small_sft_flash_coloring.cu']",
     "sources = [args.output/'ticket-binding.cpp', args.output/'ticket.cu', args.output/'flash_bwd_kernel.h', here/'small_sft_flash_ticket_sync.cuh']", 1),
    ('sources=[str(p) for p in sources]',
     'sources=[str(p) for p in (sources[:2] if reused_binding is None else sources[1:2])], extra_ldflags=[] if reused_binding is None else [str(reused_binding)]', 1),
    ("name='small_sft_flash_coloring_ext'", "name='small_sft_flash_ticket_ext'", 1),
    ('-DFLASH_NAMESPACE=small_sft_colored_flash', '-DFLASH_NAMESPACE=small_sft_ticket_flash', 1),
    ('Native body unchanged; 18 ordered launch phases use one dQ workspace.',
     'Native arithmetic with bounded per-query tickets and a persistent key-major queue.', 1),
])
exec(compile(source, __file__+':ticket-build', 'exec'), globals())
