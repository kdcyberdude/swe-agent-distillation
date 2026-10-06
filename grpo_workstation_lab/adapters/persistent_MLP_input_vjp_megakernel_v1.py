"""DISABLED standalone persistent 2-GEMM→tile-ADD training candidate.

No model/factory registration. Original Marlin forward, GELU derivatives,
checkpointing and caller-owned dense staging are outside this primitive.
Triton FP32 reduction order and autograd branch-add order are NOT qualified.
"""
import triton
import triton.language as tl

ENABLED_BY_DEFAULT = False
BLOCK_M, BLOCK_N, BLOCK_K = 32, 64, 64
NUM_WARPS, NUM_STAGES = 4, 2
MAX_SHARED_BYTES = 99 * 1024
MAX_POLLS = 131072


def require(condition, message):
    if not condition:
        raise ValueError(message)


def task_layout(rows, columns):
    require(type(rows) is int and 1 <= rows <= 1024 and type(columns) is int and columns > 0,
        'One original checkpoint chunk of1..1024 rows required')
    tiles = triton.cdiv(rows, BLOCK_M) * triton.cdiv(columns, BLOCK_N)
    return {'tiles': tiles, 'tasks': 3 * tiles, 'order_per_tile': ('gate_GEMM', 'up_GEMM', 'BF16_ADD'),
        'workspace_bytes': 3 * rows * columns * 2 + tiles * 4 + 12,
        'producer_K': 21504, 'separate_GEMM_BF16_rounds': True,
        'estimated_staged_tiles_plus_accumulator_bytes':
            NUM_STAGES * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * 2 + BLOCK_M * BLOCK_N * 4}


@triton.jit
def _persistent_pair(GateGrad, UpGrad, GateWeight, UpWeight, GateDX, UpDX, SumDX,
                     Ready, Control, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     POLL_LIMIT: tl.constexpr):
    # Control = next ticket, failure bits, completed ADD tasks.
    # Monotonic interleaved tickets put BOTH producers before their consumer.
    columns = tl.cdiv(N, BN)
    total_tasks = 3 * tl.cdiv(M, BM) * columns
    task = tl.atomic_add(Control, 1, sem='relaxed', scope='gpu')
    while task < total_tasks:
        tile = task // 3
        kind = task % 3
        rows = (tile // columns) * BM + tl.arange(0, BM)
        cols = (tile % columns) * BN + tl.arange(0, BN)
        output_mask = (rows[:, None] < M) & (cols[None, :] < N)
        offsets = rows[:, None] * N + cols[None, :]
        if kind < 2:
            if kind == 0:
                Gradient, Weight, Destination = GateGrad, GateWeight, GateDX
            else:
                Gradient, Weight, Destination = UpGrad, UpWeight, UpDX
            accumulator = tl.full((BM, BN), 0, tl.float32)
            for block in range(tl.cdiv(K, BK)):
                kk = block * BK + tl.arange(0, BK)
                left = tl.load(Gradient + rows[:, None] * K + kk[None, :],
                    mask=(rows[:, None] < M) & (kk[None, :] < K), other=0)
                right = tl.load(Weight + kk[:, None] * N + cols[None, :],
                    mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
                accumulator = tl.dot(left, right, accumulator, input_precision='ieee', out_dtype=tl.float32)
            # Preserve EACH BF16 matrix-result boundary before branch addition.
            rounded = accumulator.to(tl.bfloat16)
            nonfinite = output_mask & ~((rounded == rounded) & (tl.abs(rounded.to(tl.float32)) < float('inf')))
            bad = tl.sum(tl.reshape(nonfinite.to(tl.int32), (BM * BN,)), 0) > 0
            tl.atomic_or(Control + 1, bad.to(tl.int32), sem='relaxed', scope='gpu')
            tl.store(Destination + offsets, rounded, output_mask)
            # All CTA stores precede one release publication of this producer.
            tl.debug_barrier()
            tl.atomic_add(Ready + tile, 1, sem='release', scope='gpu')
        else:
            ready = tl.atomic_add(Ready + tile, 0, sem='acquire', scope='gpu')
            polls = 0
            while (ready != 2) & (polls < POLL_LIMIT):
                ready = tl.atomic_add(Ready + tile, 0, sem='acquire', scope='gpu')
                polls += 1
            if ready == 2:
                tl.debug_barrier()
                gate = tl.load(GateDX + offsets, output_mask, other=0).to(tl.float32)
                up = tl.load(UpDX + offsets, output_mask, other=0).to(tl.float32)
                value = (gate + up).to(tl.bfloat16)
                nonfinite = output_mask & ~((value == value) & (tl.abs(value.to(tl.float32)) < float('inf')))
                bad = tl.sum(tl.reshape(nonfinite.to(tl.int32), (BM * BN,)), 0) > 0
                tl.atomic_or(Control + 1, bad.to(tl.int32) * 4, sem='relaxed', scope='gpu')
                tl.store(SumDX + offsets, value, output_mask)
            else:
                # Bounded failure: never read an unpublished producer tile.
                tl.atomic_or(Control + 1, 2, sem='relaxed', scope='gpu')
                tl.store(SumDX + offsets, float('nan'), output_mask)
            tl.atomic_add(Control + 2, 1, sem='relaxed', scope='gpu')
        task = tl.atomic_add(Control, 1, sem='relaxed', scope='gpu')


def input_vjp_pair(gate_grad, up_grad, gate_weight, up_weight, *, enabled=ENABLED_BY_DEFAULT):
    """Default = original separate torch BF16 GEMMs/add. True = HELD candidate.

    Returns separate producer outputs too, for mandatory raw-byte comparison.
    Caller must establish actual ownership before enabling; no caller is wired.
    """
    import torch
    require(type(enabled) is bool, 'Explicit bool opt-in required')
    operands = (gate_grad, up_grad, gate_weight, up_weight)
    require(all(value.dtype == torch.bfloat16 and value.ndim == 2 and value.is_contiguous()
        for value in operands) and len({value.device for value in operands}) == 1
        and gate_grad.shape == up_grad.shape and gate_weight.shape == up_weight.shape
        and gate_grad.shape[1] == gate_weight.shape[0]
        and not gate_weight.requires_grad and not up_weight.requires_grad,
        'Same-device contiguous BF16 cotangents and full frozen operands required')
    require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
        'Original full FP32 BF16 reduction control required')
    if not enabled:
        gate, up = gate_grad.matmul(gate_weight), up_grad.matmul(up_weight)
        return gate, up, gate + up, {'persistent_compute_launches': 0, 'mode': 'original_torch'}
    require(gate_grad.device.type == 'cuda', 'Persistent candidate requires admitted actual CUDA operands')
    m, k = gate_grad.shape; n = gate_weight.shape[1]
    require(k == 21504 and n == 5376, 'Only original actual MLP dimensions supported')
    layout = task_layout(m, n)
    device = gate_grad.device
    require(torch.cuda.get_device_capability(device) in ((8, 9), (12, 0)), 'Only4090/5090 targets; no Hopper-only binary')
    properties = torch.cuda.get_device_properties(device)
    workers = min(properties.multi_processor_count, layout['tiles'])
    outputs = tuple(torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(3))
    ready = torch.zeros(layout['tiles'], dtype=torch.int32, device=device)
    control = torch.zeros(3, dtype=torch.int32, device=device)
    arguments = (*operands, *outputs, ready, control)
    options = {'M': m, 'N': n, 'K': k, 'BM': BLOCK_M, 'BN': BLOCK_N, 'BK': BLOCK_K,
        'POLL_LIMIT': MAX_POLLS, 'num_warps': NUM_WARPS, 'num_stages': NUM_STAGES}
    compiled = _persistent_pair.warmup(*arguments, grid=(workers,), **options)
    require(compiled.metadata.shared <= min(MAX_SHARED_BYTES, properties.shared_memory_per_block_optin),
        'Actual compiled shared memory must fit consumer99KiB cap')
    # One persistent COMPUTE launch. Framework workspace zeroing is separate.
    _persistent_pair[(workers,)](*arguments, **options)
    tickets, failures, completed = control.cpu().tolist()
    require(failures == 0 and completed == layout['tiles'] and tickets == layout['tasks'] + workers,
        'Persistent dependency/finite/completion guard failed; never qualify these outputs')
    return (*outputs, {'persistent_compute_launches': 1, 'framework_workspace_zeroing_separate': True,
        'mode': 'unqualified_persistent_candidate', 'workers': workers, 'layout': layout,
        'compiled_shared_bytes': compiled.metadata.shared, 'dependency_poll_limit': MAX_POLLS,
        'exact_CUBLAS_or_autograd_add_bytes_qualified': False})


if __name__ == '__main__':
    import json
    import torch
    require(not torch.cuda.is_initialized(), 'CPU dry must not initialize CUDA')
    print(json.dumps({'CPU_dry_only': True, 'enabled_by_default': ENABLED_BY_DEFAULT,
        'layouts': {str(m): task_layout(m, 5376) for m in (1, 537, 575, 1024)},
        'GPU_kernel_compiled_or_run': False, 'actual_speed_or_exact_bytes_qualified': False}))
