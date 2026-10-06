"""DISABLED same-CTA twin GEMMs with a local BF16-round→ADD dependency.

Gate/up cotangents and weights are distinct. Only tile/K indices and scheduling
are shared. This unwired primitive has no full-model or runtime qualification.
"""
import hashlib
from pathlib import Path
from types import FunctionType

import triton
import triton.language as tl
import persistent_MLP_input_vjp_megakernel_v2 as previous

previous.previous.require(hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() ==
    '5eadcb63f31dfc2b5d7e0da2111a940ef610aa55a404f6cafdf575eaf5c1f2d9', 'Exact sealed persistent V2 required')
ENABLED_BY_DEFAULT = False


def task_layout(rows, columns):
    layout = previous.task_layout(rows, columns)
    layout.update(tasks=layout['tiles'], order_per_tile=('gate_GEMM_and_up_GEMM', 'local_BF16_ADD'),
        independent_gate_up_operands=True, cross_CTA_dependency_polling=False,
        estimated_staged_tiles_plus_accumulator_bytes=2 * layout['estimated_staged_tiles_plus_accumulator_bytes'],
        original_host_ready_workspace_unused=True)
    return layout


@triton.jit
def _persistent_pair(GateGrad, UpGrad, GateWeight, UpWeight, GateDX, UpDX, SumDX,
                     Ready, Control, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     POLL_LIMIT: tl.constexpr):
    # Ready/POLL_LIMIT are unused compatibility arguments for the original host.
    # Each monotonic ticket owns both producers and their local ADD output tile.
    columns = tl.cdiv(N, BN)
    total_tasks = tl.cdiv(M, BM) * columns
    task = tl.atomic_add(Control, 1, sem='relaxed', scope='gpu')
    while task < total_tasks:
        rows = (task // columns) * BM + tl.arange(0, BM)
        cols = (task % columns) * BN + tl.arange(0, BN)
        output_mask = (rows[:, None] < M) & (cols[None, :] < N)
        offsets = rows[:, None] * N + cols[None, :]
        gate_accumulator = tl.full((BM, BN), 0, tl.float32)
        up_accumulator = tl.full((BM, BN), 0, tl.float32)
        for block in range(tl.cdiv(K, BK)):
            kk = block * BK + tl.arange(0, BK)
            left_mask = (rows[:, None] < M) & (kk[None, :] < K)
            right_mask = (kk[:, None] < K) & (cols[None, :] < N)
            gate_left = tl.load(GateGrad + rows[:, None] * K + kk[None, :], left_mask, other=0)
            gate_right = tl.load(GateWeight + kk[:, None] * N + cols[None, :], right_mask, other=0)
            up_left = tl.load(UpGrad + rows[:, None] * K + kk[None, :], left_mask, other=0)
            up_right = tl.load(UpWeight + kk[:, None] * N + cols[None, :], right_mask, other=0)
            gate_accumulator = tl.dot(gate_left, gate_right, gate_accumulator, input_precision='ieee', out_dtype=tl.float32)
            up_accumulator = tl.dot(up_left, up_right, up_accumulator, input_precision='ieee', out_dtype=tl.float32)
        gate = gate_accumulator.to(tl.bfloat16)
        up = up_accumulator.to(tl.bfloat16)
        value = (gate.to(tl.float32) + up.to(tl.float32)).to(tl.bfloat16)
        gate_bad = output_mask & ~((gate == gate) & (tl.abs(gate.to(tl.float32)) < float('inf')))
        up_bad = output_mask & ~((up == up) & (tl.abs(up.to(tl.float32)) < float('inf')))
        sum_bad = output_mask & ~((value == value) & (tl.abs(value.to(tl.float32)) < float('inf')))
        flags = (tl.sum(tl.reshape(gate_bad.to(tl.int32), (BM * BN,)), 0) > 0).to(tl.int32)
        flags |= (tl.sum(tl.reshape(up_bad.to(tl.int32), (BM * BN,)), 0) > 0).to(tl.int32) * 2
        flags |= (tl.sum(tl.reshape(sum_bad.to(tl.int32), (BM * BN,)), 0) > 0).to(tl.int32) * 4
        tl.atomic_or(Control + 1, flags, sem='relaxed', scope='gpu')
        tl.store(GateDX + offsets, gate, output_mask)
        tl.store(UpDX + offsets, up, output_mask)
        tl.store(SumDX + offsets, value, output_mask)
        tl.atomic_add(Control + 2, 1, sem='relaxed', scope='gpu')
        task = tl.atomic_add(Control, 1, sem='relaxed', scope='gpu')


_scope = {**previous.input_vjp_pair.__globals__, 'task_layout': task_layout, '_persistent_pair': _persistent_pair}
_original_host = FunctionType(previous.input_vjp_pair.__code__, _scope,
    argdefs=previous.input_vjp_pair.__defaults__)
_original_host.__kwdefaults__ = previous.input_vjp_pair.__kwdefaults__


def input_vjp_pair(gate_grad, up_grad, gate_weight, up_weight, *, enabled=ENABLED_BY_DEFAULT):
    result = _original_host(gate_grad, up_grad, gate_weight, up_weight, enabled=enabled)
    if not enabled:
        return result
    info = {**result[-1], 'mode': 'unqualified_same_CTA_twin_GEMM_candidate',
        'dependency_poll_limit': None, 'cross_CTA_dependency_polling': False,
        'original_host_ready_workspace_unused': True}
    return (*result[:-1], info)
