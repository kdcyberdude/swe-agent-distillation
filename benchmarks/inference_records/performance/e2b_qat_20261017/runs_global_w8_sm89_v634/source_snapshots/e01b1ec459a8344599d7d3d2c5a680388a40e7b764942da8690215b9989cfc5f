# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any
import torch
import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import apply_alibi_to_score, apply_softcap, cdiv_fn, compute_kv_seq_mask, compute_tile_loop_bounds, find_seq_idx, init_softmax_M, load_qq_bias_tile, resolve_seq_and_query_len, softmax_step, store_segm_reduce_scalars
from vllm.v1.kv_cache_interface import KVQuantMode
logger = init_logger(__name__)
is_batch_invariant = envs.VLLM_BATCH_INVARIANT
float8_info = torch.finfo(current_platform.fp8_dtype())

@triton.jit
def _cast_kv_tile(data, Q, tensor_scale, KV_QUANT_MODE: tl.constexpr):
    """Cast a loaded KV tile to Q's dtype, dequantizing if needed.

    Modes handled inside the core kernel:

    - ``KV_QUANT_MODE == 0`` (NONE) and ``2`` (INT8 per-token-head) and
      ``3`` (FP8 per-token-head): plain cast.  Per-token-head modes apply
      their scales separately on S/P inside the loop.
    - ``KV_QUANT_MODE == 1`` (FP8 per-tensor): dequantize using the
      tensor-wide scale, unless Q is also FP8 and the caller folds the scales
      into the attention score and output accumulator.
    """
    if KV_QUANT_MODE == 1:
        if Q.dtype.is_fp8():
            return data.to(Q.dtype)
        return (data.to(tl.float32) * tl.load(tensor_scale)).to(Q.dtype)
    return data.to(Q.dtype)

@triton.jit
def _load_q_td(query_ptr, q_block_local_len, query_stride_0: tl.int64, query_stride_1: tl.int64, cur_batch_in_all_start_index, q_block_local_idx, kv_head_idx, num_queries_per_kv: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, HEAD_SIZE: tl.constexpr, HEAD_SIZE_PADDED: tl.constexpr):
    """Load Q via a 2D tensor descriptor.

    Caller guarantees (via the wrapper's ``use_td_qo`` gate):
      * ``HEAD_SIZE == HEAD_SIZE_PADDED`` (head_size is a power of 2),
      * ``num_queries_per_kv`` is a power of 2,
      * the ``num_queries_per_kv`` heads of the current KV group are
        contiguous in memory (``query_stride_1 == HEAD_SIZE``, which is
        the default vLLM query layout).

    Under those preconditions the inner two axes are flattened into one
    row of size ``num_queries_per_kv * HEAD_SIZE`` with stride 1, which
    avoids the non-power-of-2 ``block_shape`` error from the Triton
    tensor-descriptor validator.  Returns (BLOCK_M, HEAD_SIZE_PADDED).
    """
    q_base = query_ptr + (cur_batch_in_all_start_index + q_block_local_idx * BLOCK_Q) * query_stride_0 + kv_head_idx * num_queries_per_kv * query_stride_1
    q_desc = tl.make_tensor_descriptor(base=q_base, shape=(q_block_local_len, num_queries_per_kv * HEAD_SIZE), strides=(query_stride_0, 1), block_shape=(BLOCK_Q, num_queries_per_kv * HEAD_SIZE_PADDED))
    return q_desc.load([0, 0]).reshape(BLOCK_M, HEAD_SIZE_PADDED)

@triton.jit
def _load_kv_tile_td(cache_ptr, physical_block_idx_scalar, kv_head_idx, offset_in_block, stride_cache_0: tl.int64, stride_cache_1: tl.int64, stride_cache_2: tl.int64, stride_cache_3: tl.constexpr, BLOCK_SIZE: tl.constexpr, TILE_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr, HEAD_SIZE_PADDED: tl.constexpr):
    """Load a KV cache tile via tensor descriptor.

    Returns shape (TILE_SIZE, HEAD_SIZE_PADDED). Caller transposes for K.
    Tensor descriptors zero-pad reads beyond the shape boundary, so
    ``HEAD_SIZE_PADDED > HEAD_SIZE`` is handled correctly.
    """
    base = cache_ptr + physical_block_idx_scalar * stride_cache_0 + kv_head_idx * stride_cache_2
    desc = tl.make_tensor_descriptor(base=base, shape=(BLOCK_SIZE, HEAD_SIZE), strides=(stride_cache_1, stride_cache_3), block_shape=(TILE_SIZE, HEAD_SIZE_PADDED))
    return desc.load([offset_in_block, 0])

@triton.jit
def _store_output_td(base_ptr, acc, q_block_local_len, stride_token: tl.int64, stride_head: tl.int64, num_queries_per_kv: tl.constexpr, BLOCK_Q: tl.constexpr, HEAD_SIZE: tl.constexpr, HEAD_SIZE_PADDED: tl.constexpr):
    """Store an output tile via a tensor descriptor.

    The 2D and 3D epilogues differ only in ``base_ptr`` and the
    ``(stride_token, stride_head)`` pair: 2D writes directly to the
    flat output buffer, 3D writes to a single per-segment slice of
    ``segm_output_ptr``.  Descriptor shape / block_shape / reshape
    are the same in both modes, so share one helper.
    """
    acc = acc.to(base_ptr.dtype.element_ty)
    output_desc = tl.make_tensor_descriptor(base=base_ptr, shape=(q_block_local_len, num_queries_per_kv, HEAD_SIZE), strides=(stride_token, stride_head, 1), block_shape=(BLOCK_Q, num_queries_per_kv, HEAD_SIZE_PADDED))
    output_desc.store([0, 0, 0], acc.reshape(BLOCK_Q, num_queries_per_kv, HEAD_SIZE_PADDED))

@triton.jit
def kernel_unified_attention(output_ptr, query_ptr, key_cache_ptr, value_cache_ptr, sink_ptr, block_tables_ptr, seq_lens_ptr, alibi_slopes_ptr, qq_bias_ptr, scale, q_scale, k_scale, v_scale, out_scale, softcap, num_query_heads: tl.constexpr, num_queries_per_kv: tl.constexpr, block_table_stride: tl.int64, query_stride_0: tl.int64, query_stride_1: tl.int64, output_stride_0: tl.int64, output_stride_1: tl.int64, qq_bias_stride_0: tl.int64, BLOCK_SIZE: tl.constexpr, TILE_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr, HEAD_SIZE_PADDED: tl.constexpr, USE_ALIBI_SLOPES: tl.constexpr, USE_ALIBI_SQRT: tl.constexpr, USE_QQ_BIAS: tl.constexpr, USE_SOFTCAP: tl.constexpr, USE_SINKS: tl.constexpr, SLIDING_WINDOW: tl.constexpr, USE_CAUSAL: tl.constexpr, USE_PER_SEQ_CAUSAL: tl.constexpr, per_seq_causal_ptr, USE_MM_PREFIX: tl.constexpr, MAX_MM_RANGES: tl.constexpr, mm_prefix_range_ptr, rswa_prefix_lens_ptr, R_SWA_WINDOW: tl.constexpr, USE_R_SWA: tl.constexpr, stride_k_cache_0: tl.int64, stride_k_cache_1: tl.int64, stride_k_cache_2: tl.int64, stride_k_cache_3: tl.constexpr, stride_v_cache_0: tl.int64, stride_v_cache_1: tl.int64, stride_v_cache_2: tl.int64, stride_v_cache_3: tl.constexpr, query_start_len_ptr, BLOCK_Q: tl.constexpr, num_seqs: tl.int32, BLOCK_M: tl.constexpr, NUM_SEGMENTS_PER_SEQ: tl.constexpr, USE_FP8: tl.constexpr, IS_3D: tl.constexpr, segm_output_ptr=None, segm_max_ptr=None, segm_expsum_ptr=None, k_scale_cache_ptr=None, v_scale_cache_ptr=None, stride_ks_blk: int | None=None, stride_ks_slot: int | None=None, stride_ks_head: int | None=None, stride_vs_blk: int | None=None, stride_vs_slot: int | None=None, stride_vs_head: int | None=None, KV_QUANT_MODE: tl.constexpr=0, FP8_MIN: tl.constexpr=float8_info.min, FP8_MAX: tl.constexpr=float8_info.max, CHUNK_LOOKBACK: tl.constexpr=-1, CHUNK_SIZE: tl.constexpr=-1, USE_TD: tl.constexpr=False, USE_TD_QO: tl.constexpr=False, Q_IS_FP8: tl.constexpr=False, MM_PREFIX_CLAMP_SW: tl.constexpr=False):
    tl.static_assert(not IS_3D and (not USE_TD) and (not USE_TD_QO))
    tl.static_assert(HEAD_SIZE == 512 and HEAD_SIZE_PADDED == 512 and (KV_QUANT_MODE == 0) and (not USE_FP8))
    tl.static_assert(BLOCK_M == 64 and BLOCK_Q == 8 and (TILE_SIZE == 16) and (num_queries_per_kv == 8) and (num_query_heads == 8))
    offs_v = tl.arange(0, 256) + tl.program_id(2) * 256
    dim_mask_v = offs_v < HEAD_SIZE
    USE_PER_TOKEN_HEAD_SCALES: tl.constexpr = KV_QUANT_MODE >= 2 and KV_QUANT_MODE <= 3
    USE_FP8_Q_DESCALE: tl.constexpr = KV_QUANT_MODE == 1 and Q_IS_FP8
    if USE_TD:
        tl.static_assert(BLOCK_SIZE % TILE_SIZE == 0, 'USE_TD requires BLOCK_SIZE to be a multiple of TILE_SIZE')
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0
    seq_idx, q_block_local_idx, cur_batch_in_all_start_index, cur_batch_query_len, seq_len = resolve_seq_and_query_len(query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q)
    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return
    if IS_3D:
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0
    q_block_local_len = tl.minimum(BLOCK_Q, cur_batch_query_len - q_block_local_idx * BLOCK_Q)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = query_offset_0[:, None] * query_stride_0 + query_offset_1[:, None] * query_stride_1 + offs_d[None, :]
    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)
    if USE_TD_QO:
        Q = _load_q_td(query_ptr, q_block_local_len, query_stride_0, query_stride_1, cur_batch_in_all_start_index, q_block_local_idx, kv_head_idx, num_queries_per_kv, BLOCK_Q, BLOCK_M, HEAD_SIZE, HEAD_SIZE_PADDED)
    else:
        Q = tl.load(query_ptr + query_offset, mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None], other=0.0)
    block_table_offset = seq_idx * block_table_stride
    M = init_softmax_M(sink_ptr, query_offset_1, query_mask_1, segm_idx, BLOCK_M, USE_SINKS, IS_3D)
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)
    score_scale = scale
    value_scale = 1.0
    if USE_FP8_Q_DESCALE:
        score_scale = scale * tl.load(q_scale) * tl.load(k_scale)
        value_scale = tl.load(v_scale)
    context_len = seq_len - cur_batch_query_len
    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0)
    if USE_QQ_BIAS:
        qq_bias_row_ptrs = qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0
    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(context_len, seq_len, cur_batch_query_len, q_block_local_idx, segm_idx, tiles_per_segment, TILE_SIZE, BLOCK_M, BLOCK_Q, num_queries_per_kv, SLIDING_WINDOW, USE_MM_PREFIX, IS_3D, USE_CAUSAL, USE_PER_SEQ_CAUSAL, CHUNK_LOOKBACK, CHUNK_SIZE, USE_R_SWA, MM_PREFIX_CLAMP_SW, MAX_MM_RANGES, mm_prefix_range_ptr, seq_idx)
    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len
        physical_block_idx = tl.load(block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE).to(tl.int64)
        if USE_TD:
            offset_in_block = j * TILE_SIZE % BLOCK_SIZE
            physical_block_scalar = tl.load(block_tables_ptr + block_table_offset + j * TILE_SIZE // BLOCK_SIZE).to(tl.int64)
            K_load = _load_kv_tile_td(key_cache_ptr, physical_block_scalar, kv_head_idx, offset_in_block, stride_k_cache_0, stride_k_cache_1, stride_k_cache_2, stride_k_cache_3, BLOCK_SIZE, TILE_SIZE, HEAD_SIZE, HEAD_SIZE_PADDED).T
            V_load = _load_kv_tile_td(value_cache_ptr, physical_block_scalar, kv_head_idx, offset_in_block, stride_v_cache_0, stride_v_cache_1, stride_v_cache_2, stride_v_cache_3, BLOCK_SIZE, TILE_SIZE, HEAD_SIZE, HEAD_SIZE_PADDED)
        else:
            v_offset = physical_block_idx[:, None] * stride_v_cache_0 + kv_head_idx * stride_v_cache_2 + offs_v[None, :] * stride_v_cache_3 + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
            k_offset = physical_block_idx[None, :] * stride_k_cache_0 + kv_head_idx * stride_k_cache_2 + offs_d[:, None] * stride_k_cache_3 + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            K_load = tl.load(key_cache_ptr + k_offset, mask=dim_mask[:, None] & tile_mask[None, :], other=0.0)
            V_load = tl.load(value_cache_ptr + v_offset, mask=dim_mask_v[None, :] & tile_mask[:, None], other=0.0)
        K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE)
        V = _cast_kv_tile(V_load, Q, v_scale, KV_QUANT_MODE)
        if USE_PER_TOKEN_HEAD_SCALES:
            scale_idx = physical_block_idx * stride_ks_blk + seq_offset % BLOCK_SIZE * stride_ks_slot + kv_head_idx * stride_ks_head
            k_token_head_scales = tl.load(k_scale_cache_ptr + scale_idx, mask=tile_mask, other=1.0)
            v_scale_idx = physical_block_idx * stride_vs_blk + seq_offset % BLOCK_SIZE * stride_vs_slot + kv_head_idx * stride_vs_head
            v_token_head_scales = tl.load(v_scale_cache_ptr + v_scale_idx, mask=tile_mask, other=1.0)
        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = compute_kv_seq_mask(query_abs_pos, seq_offset, seq_idx, seq_len, mm_prefix_range_ptr, SLIDING_WINDOW, USE_MM_PREFIX, MAX_MM_RANGES, USE_CAUSAL, USE_PER_SEQ_CAUSAL, per_seq_causal_ptr, rswa_prefix_lens_ptr, R_SWA_WINDOW, USE_R_SWA, CHUNK_LOOKBACK, CHUNK_SIZE, MM_PREFIX_CLAMP_SW)
        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        if USE_PER_TOKEN_HEAD_SCALES:
            S += tl.dot(Q, K) * (score_scale * k_token_head_scales[None, :])
        else:
            S += score_scale * tl.dot(Q, K)
        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)
        S = tl.where(query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float('-inf'))
        if USE_ALIBI_SLOPES:
            S = apply_alibi_to_score(S, alibi_slope, seq_offset, context_len, query_pos, USE_ALIBI_SQRT)
        if USE_QQ_BIAS:
            S += load_qq_bias_tile(qq_bias_row_ptrs, seq_offset, context_len, qq_bias_stride_0)
        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[:, None]
        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            dist = context_len + qpos_lo - seq_offset[:, None]
            if USE_PER_SEQ_CAUSAL:
                is_causal_seq = tl.load(per_seq_causal_ptr + seq_idx)
                sw_mask_v = tl.where(is_causal_seq, dist < SLIDING_WINDOW, (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW))
            elif USE_CAUSAL:
                sw_mask_v = dist < SLIDING_WINDOW
            else:
                sw_mask_v = (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW)
            V = tl.where(sw_mask_v, V, 0.0)
        if USE_PER_TOKEN_HEAD_SCALES:
            P_v = (P * v_token_head_scales[None, :]).to(V.dtype)
            acc += tl.dot(P_v, V)
        else:
            acc += tl.dot(P.to(V.dtype), V)
    if IS_3D:
        if USE_FP8_Q_DESCALE:
            acc *= value_scale
        if USE_TD_QO:
            segm_base = segm_output_ptr + (cur_batch_in_all_start_index + q_block_local_idx * BLOCK_Q).to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED) + kv_head_idx * num_queries_per_kv * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED) + segm_idx * HEAD_SIZE_PADDED
            _store_output_td(segm_base, acc, q_block_local_len, num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED, NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED, num_queries_per_kv, BLOCK_Q, HEAD_SIZE, HEAD_SIZE_PADDED)
        else:
            segm_output_offset = query_offset_0[:, None].to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED) + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED) + segm_idx * HEAD_SIZE_PADDED + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
            tl.store(segm_output_ptr + segm_output_offset, acc, mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None])
        store_segm_reduce_scalars(segm_max_ptr, segm_expsum_ptr, query_offset_0, query_offset_1, segm_idx, M, L, query_mask_0, query_mask_1, num_query_heads, NUM_SEGMENTS_PER_SEQ)
    else:
        acc = acc / L[:, None]
        if USE_FP8_Q_DESCALE:
            acc *= value_scale
        if USE_FP8:
            acc = acc * tl.load(out_scale)
            acc = tl.clamp(acc, FP8_MIN, FP8_MAX)
        if USE_TD_QO:
            output_base = output_ptr + (cur_batch_in_all_start_index + q_block_local_idx * BLOCK_Q) * output_stride_0 + kv_head_idx * num_queries_per_kv * output_stride_1
            _store_output_td(output_base, acc, q_block_local_len, output_stride_0, output_stride_1, num_queries_per_kv, BLOCK_Q, HEAD_SIZE, HEAD_SIZE_PADDED)
        else:
            output_offset = query_offset_0[:, None] * output_stride_0 + query_offset_1[:, None] * output_stride_1 + offs_v[None, :]
            tl.store(output_ptr + output_offset, acc, mask=dim_mask_v[None, :] & query_mask_0[:, None] & query_mask_1[:, None])

@triton.jit
def reduce_segments(output_ptr, segm_output_ptr, segm_max_ptr, segm_expsum_ptr, seq_lens_ptr, num_seqs, num_query_heads: tl.constexpr, out_scale_inv, output_stride_0: tl.int64, output_stride_1: tl.int64, block_table_stride: tl.int64, TILE_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr, HEAD_SIZE_PADDED: tl.constexpr, query_start_len_ptr, BLOCK_Q: tl.constexpr, NUM_SEGMENTS_PER_SEQ: tl.constexpr, USE_FP8: tl.constexpr, FP8_MIN: tl.constexpr=float8_info.min, FP8_MAX: tl.constexpr=float8_info.max):
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)
    seq_idx = find_seq_idx(query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    num_segments = NUM_SEGMENTS_PER_SEQ
    tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)
    act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full([NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32)
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)
    segm_offset = query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ) + query_head_idx * NUM_SEGMENTS_PER_SEQ + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float('-inf'))
    overall_max = tl.max(segm_max)
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
    overall_expsum = tl.sum(segm_expsum)
    segm_output_offset = query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED) + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED) + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_PADDED + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
    segm_output = tl.load(segm_output_ptr + segm_output_offset, mask=segm_mask[:, None] & dim_mask[None, :], other=0.0)
    segm_output *= tl.exp(segm_max - overall_max)[:, None]
    acc_sum = tl.sum(segm_output, axis=0)
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)
    if USE_FP8:
        acc = acc * tl.load(out_scale_inv)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)
    output_offset = query_token_idx * output_stride_0 + query_head_idx * output_stride_1 + tl.arange(0, HEAD_SIZE_PADDED)
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)

def _is_gemma3_attention(head_size: int, sliding_window: int) -> bool:
    """Detect Gemma3 models via unique (head_size, sliding_window) signature.

    Gemma3 models are the only ones using sliding_window=1024 with
    head_size 128 (27B) or 256 (1B, 4B, 12B). Other SWA models use
    different window sizes (Mistral=4096, Phi-3=2047).
    """
    return sliding_window == 1024 and head_size in (128, 256)

def _get_tile_size(head_size: int, sliding_window: int, element_size: int, is_prefill: bool) -> int:
    """Select tile size with Gemma3-specific optimization."""
    if _is_gemma3_attention(head_size, sliding_window):
        return 32
    if is_prefill:
        return 32
    return 16 if element_size >= 2 else 32

def unified_attention(q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k, softmax_scale, causal, window_size, block_table, softcap, q_descale, k_descale, v_descale, seq_threshold_3D=None, num_par_softmax_segments=None, softmax_segm_output=None, softmax_segm_max=None, softmax_segm_expsum=None, alibi_slopes=None, output_scale=None, qq_bias=None, sinks=None, mm_prefix_range=None, rswa_prefix_lens=None, rswa_window: int | None=None, use_alibi_sqrt=False, kv_quant_mode: KVQuantMode=KVQuantMode.NONE, k_scale_cache=None, v_scale_cache=None, chunk_lookback=-1, use_td: bool=False, mm_prefix_clamp_sliding_window: bool=False):
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert tuple(q.shape[1:]) == (8, 512) and tuple(k.shape[1:]) == (16, 1, 512) and (k.shape == v.shape)
    assert tuple(window_size) == (-1, -1) and max_seqlen_q >= 64 and (not use_td)
    use_per_seq_causal = isinstance(causal, torch.Tensor)
    use_causal = bool(causal) if not use_per_seq_causal else True
    per_seq_causal_ptr = causal if use_per_seq_causal else None
    if kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        assert use_causal and (not use_per_seq_causal), 'INT4_PER_TOKEN_HEAD only supports causal attention'
        from vllm.v1.attention.ops.int4_per_token_head import unified_attention_int4
        if sinks is not None:
            assert sinks.shape[0] == q.shape[1], 'Sinks must be num_query_heads size'
        unified_attention_int4(q=q, k_cache=k, v_cache=v, out=out, cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q, seqused_k=seqused_k, max_seqlen_k=max_seqlen_k, softmax_scale=softmax_scale, window_size=window_size, block_table=block_table, softcap=softcap, sinks=sinks, alibi_slopes=alibi_slopes, use_alibi_sqrt=use_alibi_sqrt, qq_bias=qq_bias, output_scale=output_scale, mm_prefix_range=mm_prefix_range, k_scale_cache=k_scale_cache, v_scale_cache=v_scale_cache, seq_threshold_3D=seq_threshold_3D, num_par_softmax_segments=num_par_softmax_segments, softmax_segm_output=softmax_segm_output, softmax_segm_max=softmax_segm_max, softmax_segm_expsum=softmax_segm_expsum)
        return
    if sinks is not None:
        assert sinks.shape[0] == q.shape[1], 'Sinks must be num_query_heads size'
    use_per_token_head_scales = kv_quant_mode in (KVQuantMode.INT8_PER_TOKEN_HEAD, KVQuantMode.FP8_PER_TOKEN_HEAD)
    if use_per_token_head_scales:
        assert k_scale_cache is not None and v_scale_cache is not None, f'{kv_quant_mode.name} requires k_scale_cache / v_scale_cache'
    use_mm_prefix = False
    max_mm_ranges = 0
    if mm_prefix_range is not None:
        if mm_prefix_range.ndim == 3:
            use_mm_prefix = True
            max_mm_ranges = mm_prefix_range.shape[1]
        else:
            raise ValueError(f'Unsupported mm_prefix_range shape: {mm_prefix_range.shape}')
    use_rswa = rswa_window is not None and rswa_prefix_lens is not None
    use_alibi_slopes = alibi_slopes is not None
    use_qq_bias = qq_bias is not None
    block_size = v.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size = q.shape[2]
    BLOCK_M = 64
    BLOCK_Q = BLOCK_M // num_queries_per_kv
    launch_num_warps: int | None = 8
    launch_num_stages: int | None = 1
    tuned_large_head = head_size == 256 and max_seqlen_q > 1 and (num_queries_per_kv <= 16) and current_platform.is_device_capability_family(100)
    if tuned_large_head:
        BLOCK_M = 32
        BLOCK_Q = BLOCK_M // num_queries_per_kv
        launch_num_warps = 8
        launch_num_stages = 2
    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0
    chunk_size = -1
    if sliding_window_val > 0 and chunk_lookback > -1:
        chunk_size = sliding_window_val // (chunk_lookback + 1)
        assert chunk_size > 0, 'sliding_window must be > chunk_lookback+1'
    elif sliding_window_val <= 0:
        chunk_lookback = -1
    TILE_SIZE_PREFILL = 16
    TILE_SIZE_DECODE = _get_tile_size(head_size, sliding_window_val, q.element_size(), is_prefill=False)
    if tuned_large_head:
        TILE_SIZE_PREFILL = 128
    if use_td:
        TILE_SIZE_PREFILL = min(TILE_SIZE_PREFILL, block_size)
        TILE_SIZE_DECODE = min(TILE_SIZE_DECODE, block_size)
    head_size_padded = triton.next_power_of_2(head_size)
    _is_pow2_nq = num_queries_per_kv & num_queries_per_kv - 1 == 0
    _is_pow2_hs = head_size == head_size_padded
    use_td_qo = use_td and _is_pow2_nq and _is_pow2_hs
    if use_td_qo:
        assert q.stride(1) == head_size, f'USE_TD_QO requires contiguous query heads (q.stride(1) = {q.stride(1)} != head_size = {head_size}); set VLLM_TRITON_USE_TD=0 or pad the query layout.'
        assert out.stride(1) == head_size, f'USE_TD_QO requires contiguous output heads (out.stride(1) = {out.stride(1)} != head_size = {head_size}).'
    use_3d = not (seq_threshold_3D is None or num_par_softmax_segments is None or softmax_segm_output is None or (softmax_segm_max is None) or (softmax_segm_expsum is None) or (max_seqlen_q > 1) or (num_seqs > seq_threshold_3D) or is_batch_invariant)
    if use_per_token_head_scales:
        ks_strides = k_scale_cache.stride()
        vs_strides = v_scale_cache.stride()
        ks_blk, ks_slot, ks_head = (ks_strides[0], ks_strides[1], ks_strides[2])
        vs_blk, vs_slot, vs_head = (vs_strides[0], vs_strides[1], vs_strides[2])
        k_scale_ptr = k_scale_cache
        v_scale_ptr = v_scale_cache
    else:
        ks_blk = ks_slot = ks_head = None
        vs_blk = vs_slot = vs_head = None
        k_scale_ptr = None
        v_scale_ptr = None
    segm_output_ptr = softmax_segm_output if use_3d else None
    segm_max_ptr = softmax_segm_max if use_3d else None
    segm_expsum_ptr = softmax_segm_expsum if use_3d else None
    num_segments = num_par_softmax_segments if use_3d else 1
    grid: tuple[Any, ...]
    if not use_3d:
        grid = (total_num_q_blocks, num_kv_heads, 2)
        tile_size = TILE_SIZE_PREFILL
    else:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = TILE_SIZE_DECODE
    launch_kwargs: dict[str, int] = {}
    if launch_num_warps is not None:
        launch_kwargs['num_warps'] = launch_num_warps
    if launch_num_stages is not None:
        launch_kwargs['num_stages'] = launch_num_stages
    kernel_unified_attention[grid](output_ptr=out, segm_output_ptr=segm_output_ptr, segm_max_ptr=segm_max_ptr, segm_expsum_ptr=segm_expsum_ptr, query_ptr=q, key_cache_ptr=k, value_cache_ptr=v, sink_ptr=sinks, block_tables_ptr=block_table, seq_lens_ptr=seqused_k, alibi_slopes_ptr=alibi_slopes, qq_bias_ptr=qq_bias, k_scale_cache_ptr=k_scale_ptr, v_scale_cache_ptr=v_scale_ptr, scale=softmax_scale, q_scale=q_descale, k_scale=k_descale, v_scale=v_descale, out_scale=1 / output_scale if output_scale is not None else 1.0, softcap=softcap, num_query_heads=num_query_heads, num_queries_per_kv=num_queries_per_kv, block_table_stride=block_table.stride(0), query_stride_0=q.stride(0), query_stride_1=q.stride(1), output_stride_0=out.stride(0), output_stride_1=out.stride(1), qq_bias_stride_0=qq_bias.stride(0) if use_qq_bias else 0, BLOCK_SIZE=block_size, TILE_SIZE=tile_size, HEAD_SIZE=head_size, HEAD_SIZE_PADDED=head_size_padded, USE_ALIBI_SLOPES=use_alibi_slopes, USE_ALIBI_SQRT=use_alibi_sqrt, USE_QQ_BIAS=use_qq_bias, USE_SOFTCAP=softcap > 0, USE_SINKS=sinks is not None, SLIDING_WINDOW=1 + window_size[0], USE_CAUSAL=use_causal, USE_PER_SEQ_CAUSAL=use_per_seq_causal, per_seq_causal_ptr=per_seq_causal_ptr, USE_MM_PREFIX=use_mm_prefix, MAX_MM_RANGES=max_mm_ranges, mm_prefix_range_ptr=mm_prefix_range, rswa_prefix_lens_ptr=rswa_prefix_lens if use_rswa else seqused_k, R_SWA_WINDOW=rswa_window or 0, USE_R_SWA=use_rswa, stride_k_cache_0=k.stride(0), stride_k_cache_1=k.stride(1), stride_k_cache_2=k.stride(2), stride_k_cache_3=k.stride(3), stride_v_cache_0=v.stride(0), stride_v_cache_1=v.stride(1), stride_v_cache_2=v.stride(2), stride_v_cache_3=v.stride(3), stride_ks_blk=ks_blk, stride_ks_slot=ks_slot, stride_ks_head=ks_head, stride_vs_blk=vs_blk, stride_vs_slot=vs_slot, stride_vs_head=vs_head, query_start_len_ptr=cu_seqlens_q, BLOCK_Q=BLOCK_Q, num_seqs=num_seqs, BLOCK_M=BLOCK_M, NUM_SEGMENTS_PER_SEQ=num_segments, USE_FP8=output_scale is not None, IS_3D=use_3d, KV_QUANT_MODE=kv_quant_mode, Q_IS_FP8=q.dtype == current_platform.fp8_dtype(), CHUNK_LOOKBACK=chunk_lookback, CHUNK_SIZE=chunk_size, USE_TD=use_td, USE_TD_QO=use_td_qo, MM_PREFIX_CLAMP_SW=mm_prefix_clamp_sliding_window, **launch_kwargs)
    if use_3d:
        reduce_segments[q.shape[0], num_query_heads](output_ptr=out, segm_output_ptr=softmax_segm_output, segm_max_ptr=softmax_segm_max, segm_expsum_ptr=softmax_segm_expsum, seq_lens_ptr=seqused_k, num_seqs=num_seqs, num_query_heads=num_query_heads, out_scale_inv=1 / output_scale if output_scale is not None else 1.0, output_stride_0=out.stride(0), output_stride_1=out.stride(1), block_table_stride=block_table.stride(0), TILE_SIZE=TILE_SIZE_DECODE, HEAD_SIZE=head_size, HEAD_SIZE_PADDED=head_size_padded, query_start_len_ptr=cu_seqlens_q, BLOCK_Q=BLOCK_Q, NUM_SEGMENTS_PER_SEQ=num_par_softmax_segments, USE_FP8=output_scale is not None)
