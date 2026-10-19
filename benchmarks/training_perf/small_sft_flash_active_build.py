"""Keep all native attention work; omit ordering hooks only for zero incoming tiles."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).parent
option = sys.argv.index('--flags-proof')
flags_proof = Path(sys.argv[option+1])
del sys.argv[option:option+2]
proof = json.loads((flags_proof/'result.json').read_text())
assert proof['passed'] and proof['flags']['cases'] == 24 and len(proof['rows']) == 180


def exact(source, edits):
    changed = source
    for before, after, count in edits:
        assert changed.count(before) == count, before
        changed = changed.replace(before, after)
    inverse = changed
    for before, after, _ in reversed(edits):
        inverse = inverse.replace(after, before)
    assert inverse == source
    return changed


def augment(output):
    _ticket_generator(output)
    helper = (HERE/'small_sft_flash_ticket_sync.cuh').read_text()
    helper = exact(helper, [
        ('small_sft_ticket_sync', 'small_sft_active_sync', 2),
        ('#include <cuda/atomic>', '#include <cuda/atomic>\n#include <cstdint>', 1),
        ('    int* control;  // next job, failure (neither is a floating-point accumulator)',
         '    int* control;  // next job, failure (neither is a floating-point accumulator)\n    const int* active;', 1)])
    (output/'active-sync.cuh').write_text(helper)
    path = output/'ticket.cu'
    scan = '''    bool nonzero = false;
    for (int index = threadIdx.x; index < 64*256; index += 256) {
        const int row = int(blockIdx.x)*64 + index/256;
        if (row < params.seqlen_q) {
            const int64_t offset = int64_t(row)*params.do_row_stride
                + int64_t(blockIdx.z)*params.do_head_stride + index%256;
            nonzero |= (reinterpret_cast<const uint16_t*>(params.do_ptr)[offset] & 0x7fff) != 0;
        }
    }
    const int active = __syncthreads_or(nonzero);
'''
    path.write_text(exact(path.read_text(), [
        ('    FLASH_NAMESPACE::compute_dot_do_o<true, Traits>(params);',
         '    FLASH_NAMESPACE::compute_dot_do_o<true, Traits>(params);\n'+scan, 1),
        ('        params.tickets[blockIdx.z*((params.seqlen_q+63)/64)+blockIdx.x] = max(0, 2*int(blockIdx.x)-16);',
         '        params.tickets[blockIdx.z*((params.seqlen_q+63)/64)+blockIdx.x] = max(0, 2*int(blockIdx.x)-16);\n        params.control[2+blockIdx.z*((params.seqlen_q+63)/64)+blockIdx.x] = active;', 1),
        ('auto control = at::empty({2}, query.options().dtype(at::kInt));',
         'auto control = at::empty({2+8*((length+63)/64)}, query.options().dtype(at::kInt));', 1),
        ('params.tickets = tickets.data_ptr<int>(); params.control = control.data_ptr<int>();',
         'params.tickets = tickets.data_ptr<int>(); params.control = control.data_ptr<int>();\n    params.active = control.data_ptr<int>()+2;', 1)]))
    path = output/'flash_bwd_kernel.h'
    path.write_text(exact(path.read_text(), [
        ('                if (!small_sft_active_sync::before(params, bidh, m_block, n_block)) return;',
         '                const bool ordered = params.active[bidh*((params.seqlen_q+63)/64)+m_block] != 0;\n                if (ordered && !small_sft_active_sync::before(params, bidh, m_block, n_block)) return;', 1),
        ('                small_sft_active_sync::after(params, bidh, m_block, n_block);',
         '                if (ordered) small_sft_active_sync::after(params, bidh, m_block, n_block);', 1)]))
    path = output/'generation.json'
    generation = json.loads(path.read_text())
    generation.update(active_flags_proof=str(flags_proof), all_additional_source_inverses_exact=True,
        flag_storage='Fourth output control[2:] is immutable head-major int32 query-tile flags; control[:2] remains next-job/failure.',
        scope='All original native products, zeroing, casts and descending tile loops retained. '
              'Preprocess scans actual represented BF16 incoming bits, with real-token bounds and native strides. '
              'Only zero-tile dQ ordering hooks are omitted. Nonzero tiles use identical full ordering. '
              'Same one FP32 workspace plus ~16KiB immutable flags; no useful work credit changed. '
              'No CUDA correctness, repeatability, resource or performance qualification yet.')
    path.write_text(json.dumps(generation, indent=2)+'\n')
    subprocess.run([sys.executable, str(HERE/'small_sft_flash_active_probe.py'),
                    '--inspect', '--output', str(output/'active-probe-inspect')],
                   check=True, timeout=15)


source = (HERE/'small_sft_flash_ticket_build.py').read_text()
source = exact(source, [
    ('small_sft_ticket', 'small_sft_active', source.count('small_sft_ticket')),
    ('small_sft_flash_ticket_ext', 'small_sft_flash_active_ext', 1),
    ("str(HERE/'small_sft_flash_ticket_sync.cuh')", "str(output/'active-sync.cuh')", 1),
    ("here/'small_sft_flash_ticket_sync.cuh'", "args.output/'active-sync.cuh'", 1),
    ("source = (HERE/'small_sft_flash_coloring_build.py').read_text()",
     "_ticket_generator = make_ticket\nmake_ticket = augment\nsource = (HERE/'small_sft_flash_coloring_build.py').read_text()", 1)])
exec(compile(source, __file__+':active-tile-build', 'exec'), globals())
