"""Derive a transport-only Marlin prototype and prove its packed-copy geometry."""
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'marlin_tma_source_v379'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/marlin_bulk_v380')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('x') as stream:
        stream.write(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    receipt = json.loads((ORIGINAL / 'receipt.json').read_text())
    assert all(sha(ORIGINAL / Path(r['path']).name) == r['sha256'] for r in receipt['files'])
    native = (ORIGINAL / 'marlin_template.h').read_text()
    changes = [
        ('const bool is_zp_float   // is zero point of float16 type?',
         'const bool is_zp_float,\n          const bool use_bulk   // transport only'),
        ('__global__ void Marlin(', '__global__ void MarlinBulk('),
        ('  extern __shared__ int4 sh[];', '''  extern __shared__ int4 sh[];
  __shared__ __align__(8) unsigned long long bulk_barriers[stages];
  unsigned bulk_valid = 0, bulk_phase = 0;
  if constexpr (use_bulk) {
    static_assert(a_type_id == vllm::kBFloat16.id() && b_type_id == vllm::kU4B8.id());
    static_assert(c_type_id == vllm::kBFloat16.id() && s_type_id == vllm::kBFloat16.id());
    static_assert(threads == 256 && thread_n_blocks == 16 && thread_k_blocks == 4);
    if (threadIdx.x == 0) {
      #pragma unroll
      for (int i = 0; i < stages; i++) {
        unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&bulk_barriers[i]));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
  }'''),
        ('  auto fetch_to_shared = [&](int pipe, int a_off, bool pred = true) {',
         '''  auto fetch_to_shared = [&](int pipe, int a_off, bool pred = true) {
    if constexpr (use_bulk)
      bulk_valid = pred ? bulk_valid | (1u << pipe) : bulk_valid & ~(1u << pipe);'''),
        ('''  #pragma unroll
      for (int i = 0; i < (b_sh_wr_iters * b_thread_vecs); i++) {
        constexpr int count = div_ceil(b_sh_stride, threads);
        int b_gl_idx =
            b_gl_rd + (i % count) * threads +
            b_gl_stride * (i / count) * div_ceil(threads, b_sh_stride);

        cp_async4(&sh_b_stage[threads * i + threadIdx.x], &B[b_gl_idx]);
      }''', '''      if constexpr (use_bulk) {
        if (threadIdx.x == 0) {
          unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&bulk_barriers[pipe]));
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
              :: "r"(bar), "r"(b_sh_stage * 16) : "memory");
          #pragma unroll
          for (int row = 0; row < thread_k_blocks; row++) {
            unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(sh_b_stage + row * b_sh_stride));
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                :: "r"(dst), "l"(B + b_gl_rd + row * b_gl_stride), "r"(b_sh_stride * 16), "r"(bar) : "memory");
          }
        }
      } else {
        #pragma unroll
        for (int i = 0; i < (b_sh_wr_iters * b_thread_vecs); i++) {
          constexpr int count = div_ceil(b_sh_stride, threads);
          int b_gl_idx = b_gl_rd + (i % count) * threads +
              b_gl_stride * (i / count) * div_ceil(threads, b_sh_stride);
          cp_async4(&sh_b_stage[threads * i + threadIdx.x], &B[b_gl_idx]);
        }
      }'''),
        ('  auto wait_for_stage = [&]() {', '  auto wait_for_stage = [&](int pipe) {'),
        ('    cp_async_wait<stages - 2>();', '''    cp_async_wait<stages - 2>();
    if constexpr (use_bulk) {
      if (bulk_valid & (1u << pipe)) {
        unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&bulk_barriers[pipe]));
        unsigned parity = (bulk_phase >> pipe) & 1u;
        asm volatile("{ .reg .pred ready; bulk_wait: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1; @!ready bra bulk_wait; }"
            :: "r"(bar), "r"(parity) : "memory");
        bulk_phase ^= 1u << pipe;
      }
    }'''),
        ('    wait_for_stage();\n    fetch_to_registers(0, 0);', '    wait_for_stage(0);\n    fetch_to_registers(0, 0);'),
        ('          wait_for_stage();', '          wait_for_stage(pipe % stages);'),
    ]
    derived, edits = native, []
    for before, after in changes:
        assert before in derived
        edits.append(dict(before=before, after=after, count=derived.count(before)))
        derived = derived.replace(before, after)
    restored = derived
    for edit in reversed(edits):
        assert restored.count(edit['after']) == edit['count']
        restored = restored.replace(edit['after'], edit['before'])
    assert restored == native
    # Compare every original per-thread vector against independent rectangular rows.
    geometry = []
    for n, k in ((2560, 1536), (5120, 1536), (12288, 1536), (24576, 1536), (1536, 6144), (1536, 12288)):
        stride, shared_stride = n // 2, 128
        for col in {0, n // 256 - 1}:
            for kr in {0, k // 64 - 1}:
                offsets = {}
                for thread in range(256):
                    base = stride * (thread // shared_stride) + thread % shared_stride
                    base += shared_stride * col + stride * 4 * kr
                    for i in range(2):
                        offsets[256 * i + thread] = base + stride * i * 2
                expected = {row * 128 + j: stride * (kr * 4 + row) + col * 128 + j
                    for row in range(4) for j in range(128)}
                assert offsets == expected
                geometry.append(dict(N=n, K=k, slice_col=col, slice_row=kr, vectors=512))
    # Track native prologue/tail waits across persistent slices, with reusable phases.
    phases, pipeline = [0] * 4, []
    for count in range(1, 193):
        valid, outstanding, completed, issued = [False] * 4, {}, [], 0
        def fetch(stage, pred):
            global issued
            assert stage not in outstanding
            valid[stage] = pred
            if pred:
                outstanding[stage] = issued
                issued += 1
        def wait(stage):
            if valid[stage] and stage in outstanding:
                completed.append(outstanding.pop(stage))
                phases[stage] ^= 1
            elif valid[stage]:
                raise AssertionError('Native pipeline would wait twice on a completed phase')
        for stage in range(3):
            fetch(stage, stage < count)
        wait(0)
        remaining, pipe = count, 0
        while remaining:
            fetch((pipe + 3) % 4, remaining >= 4)
            pipe += 1
            wait(pipe % 4)
            remaining -= 1
        assert issued == count and completed == list(range(count)) and not outstanding
        pipeline.append(dict(tiles=count, issued=issued, completed=len(completed), phases=list(phases)))
    RUNTIME.mkdir(exist_ok=False)
    headers = RUNTIME / 'headers'
    headers.mkdir()
    for row in receipt['files']:
        source = ORIGINAL / Path(row['path']).name
        (headers / source.name).write_bytes(source.read_bytes())
    (headers / 'core').mkdir()
    scalar = HERE.parent / 'marlin_dispatch_source_v336/scalar_type.hpp'
    (headers / 'core/scalar_type.hpp').write_bytes(scalar.read_bytes())
    (headers / 'marlin_bulk_template.h').write_text(derived)
    (HERE / 'transport.patch').write_text(''.join(difflib.unified_diff(native.splitlines(True), derived.splitlines(True),
        fromfile='native/marlin_template.h', tofile='prototype/marlin_bulk_template.h')))
    write(HERE / 'derivation.json', dict(passed=True, exact_inverse=True, edits=edits,
        original_sha256=sha(ORIGINAL / 'marlin_template.h'), derived_sha256=sha(headers / 'marlin_bulk_template.h'),
        source_sha256=sha(Path(__file__)), native_copy_geometry=geometry, pipeline=pipeline,
        headers=str(headers), scope='Source derivation, all512 vector addresses at original boundary slices, '
            'and abstract persistent4-stage issue/wait/tail phases. Not CUDA compilation or memory-synchronization proof. '
            'Only B transfer and completion change; original A/scale copies, dequantization, MMA and reductions remain.'))
    print(json.dumps(dict(passed=True, vector_address_cases=len(geometry), pipeline_lengths=len(pipeline), headers=str(headers))))
