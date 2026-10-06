"""DISABLED V3: only explicitly pipeline the original32x64x64 K-loop."""
import hashlib
from pathlib import Path
from types import FunctionType
import triton
import triton.language as tl
import persistent_MLP_input_vjp_megakernel_v2 as previous

previous.previous.require(hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() ==
    '5eadcb63f31dfc2b5d7e0da2111a940ef610aa55a404f6cafdf575eaf5c1f2d9', 'Exact sealed persistent V2 required')
ENABLED_BY_DEFAULT, task_layout = previous.ENABLED_BY_DEFAULT, previous.task_layout

@triton.jit
def _persistent_pair(GateGrad, UpGrad, GateWeight, UpWeight, GateDX, UpDX, SumDX, Ready, Control, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, POLL_LIMIT: tl.constexpr):
    columns = tl.cdiv(N, BN)
    total_tasks = 3 * tl.cdiv(M, BM) * columns
    task = tl.atomic_add(Control, 1, sem='relaxed', scope='gpu')
    while task < total_tasks:
        tile = task // 3
        kind = task % 3
        rows = tile // columns * BM + tl.arange(0, BM)
        cols = tile % columns * BN + tl.arange(0, BN)
        output_mask = (rows[:, None] < M) & (cols[None, :] < N)
        offsets = rows[:, None] * N + cols[None, :]
        if kind < 2:
            if kind == 0:
                Gradient, Weight, Destination = (GateGrad, GateWeight, GateDX)
            else:
                Gradient, Weight, Destination = (UpGrad, UpWeight, UpDX)
            accumulator = tl.full((BM, BN), 0, tl.float32)
            for block in tl.range(0, tl.cdiv(K, BK), num_stages=2):
                kk = block * BK + tl.arange(0, BK)
                left = tl.load(Gradient + rows[:, None] * K + kk[None, :], mask=(rows[:, None] < M) & (kk[None, :] < K), other=0)
                right = tl.load(Weight + kk[:, None] * N + cols[None, :], mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
                accumulator = tl.dot(left, right, accumulator, input_precision='ieee', out_dtype=tl.float32)
            rounded = accumulator.to(tl.bfloat16)
            nonfinite = output_mask & ~((rounded == rounded) & (tl.abs(rounded.to(tl.float32)) < float('inf')))
            bad = tl.sum(tl.reshape(nonfinite.to(tl.int32), (BM * BN,)), 0) > 0
            tl.atomic_or(Control + 1, bad.to(tl.int32), sem='relaxed', scope='gpu')
            tl.store(Destination + offsets, rounded, output_mask)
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
                tl.atomic_or(Control + 1, 2, sem='relaxed', scope='gpu')
                tl.store(SumDX + offsets, float('nan'), output_mask)
            tl.atomic_add(Control + 2, 1, sem='relaxed', scope='gpu')
        task = tl.atomic_add(Control, 1, sem='relaxed', scope='gpu')


# Unchanged V2 operand/device/COMMON/resource/completion guards and default math.
input_vjp_pair = FunctionType(previous.input_vjp_pair.__code__,
    {**previous.input_vjp_pair.__globals__, '_persistent_pair': _persistent_pair},
    argdefs=previous.input_vjp_pair.__defaults__, closure=previous.input_vjp_pair.__closure__)
input_vjp_pair.__kwdefaults__ = previous.input_vjp_pair.__kwdefaults__
