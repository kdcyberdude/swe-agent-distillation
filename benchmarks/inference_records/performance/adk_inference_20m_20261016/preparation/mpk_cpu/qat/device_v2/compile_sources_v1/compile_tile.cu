// CPU-only compiler harness; this global entry is never launched by the check.
#include "qat_tile.cuh"
extern "C" __global__ void compile_original_qat_tile(
    const nv_bfloat16* x, const int32_t* w, const nv_bfloat16* s,
    nv_bfloat16* y) {
  gemma31b_qat_v2::tile_m1_n64_k128(x, w, s, y);
}
