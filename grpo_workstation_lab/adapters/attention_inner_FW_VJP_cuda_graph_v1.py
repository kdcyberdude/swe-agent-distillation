"""DISABLED one-key original inner attention FW/VJP CUDA graph diagnostic.

Caller must establish actual GPU ownership before enabling. No production
backend registration, CPU transfers/accumulation or original attention edits.
Capture failure poisons this isolated object; no guessed recovery/replay.
"""
import math
import os
import time

import torch
import gemma_tiled_efficient_training_v4 as kernel

ENABLED_BY_DEFAULT = False
MAX_STATIC_BYTES = 128 * 2**20
MAX_RETAINED_AND_RESULT_BYTES = 256 * 2**20
GPU_FREE_RESERVE_BYTES = 512 * 2**20


def require(ok, reason):
    if not ok: raise ValueError(reason)


def stride_storage_bytes(shape, stride, element_bytes):
    require(len(shape) == len(stride) and all(type(n) is int and n > 0 for n in shape)
        and all(type(s) is int and s >= 0 for s in stride), 'Positive shapes/nonnegative exact strides required')
    extent = 1
    for step, size in sorted((step, size) for step, size in zip(stride, shape) if size > 1):
        require(step >= extent, 'Overlapping/zero strides unsupported; original fallback required')
        extent += (size - 1) * step
    return extent * element_bytes


def exact_key(query, key, value, dy, q_start, k_start, window, scaling):
    inputs = (query, key, value, dy)
    require(all(t.ndim == 4 for t in inputs) and len({t.device for t in inputs}) == 1
        and query.dtype == dy.dtype == torch.bfloat16 and key.dtype == value.dtype == torch.float32
        and tuple(query.shape) == tuple(dy.shape) and tuple(key.shape) == tuple(value.shape)
        and query.shape[:2] == (1, 4) and 1 <= query.shape[2] <= 1024,
        'Exact four-Q BF16 / unrepeated FP32 KV / BF16 cotangent required')
    require(type(q_start) is type(k_start) is int and q_start >= 0 and k_start >= 0
        and type(scaling) is float and math.isfinite(scaling)
        and q_start + query.shape[2] == k_start + key.shape[2], 'Original starts/end/scaling required')
    require((window is None and key.shape[1] == 1 and query.shape[3] == key.shape[3] == 512 and k_start == 0
        and key.shape[2] <= 8767) or (window == 1024 and key.shape[1] == 2
        and query.shape[3] == key.shape[3] == 256 and k_start == max(0, q_start - 1023)
        and key.shape[2] <= 2047 and q_start + query.shape[2] <= 8767),
        'Only bounded original global/local layouts; no inherited32k graph proof')
    storage_bytes = sum(stride_storage_bytes(tuple(t.shape), t.stride(), t.element_size()) for t in inputs)
    require(storage_bytes <= MAX_STATIC_BYTES, 'Exact stride extent exceeds static128MiB cap')
    metadata = tuple((tuple(t.shape), t.stride(), t.dtype, t.device, t.storage_offset()) for t in inputs)
    return (metadata, q_start, k_start, window, scaling), storage_bytes


def original_inner(query, key, value, dy, q_start, k_start, window, scaling):
    with torch.enable_grad():
        q, k, v = (t.detach().requires_grad_() for t in (query, key, value))
        output = kernel._attend(q, k, v, q_start, k_start, window, scaling)
        gradients = torch.autograd.grad(output, (q, k, v), dy)
    return (output, *gradients)


class SingleInnerGraph:
    def __init__(self, *, enabled=ENABLED_BY_DEFAULT):
        require(type(enabled) is bool, 'Explicit bool opt-in required')
        self.enabled = enabled
        self._graph = self._key = self._device = self._retired_pool = None
        self._static = self._results = ()
        self._poisoned = False
        self.readout = {'mode': 'original_inner', 'GPU_capture_or_replay_qualified': False}

    def _pool_bytes(self, pool):
        rows = torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False)
        require(all(tuple(row['segment_pool_id']) == tuple(pool) for row in rows), 'Actual private pool identity differs')
        return sum(row['total_size'] for row in rows)

    def _capture(self, inputs, scalar_args, metadata, storage_bytes):
        setup_started = time.monotonic()
        device = inputs[0].device
        self._device = device
        with torch.cuda.device(device):
            require(torch.cuda.get_device_capability(device) in ((8, 9), (12, 0)), 'Only original4090/5090 diagnostic targets')
            require(self._retired_pool is None or self._pool_bytes(self._retired_pool) == 0,
                'Retired pool still reserved; refuse another capture')
            require(torch.cuda.mem_get_info(device)[0] >= MAX_RETAINED_AND_RESULT_BYTES + GPU_FREE_RESERVE_BYTES,
                'Actual graph budget plus512MiB driver free reserve required')
            self._static = tuple(torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=device).copy_(t) for t in inputs)
            stream, current = torch.cuda.Stream(device=device), torch.cuda.current_stream(device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    warm = original_inner(*self._static, *scalar_args)
                    del warm
            current.wait_stream(stream); torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph(); self._graph = graph
            self._poisoned = True
            with torch.cuda.stream(stream):
                graph.capture_begin(capture_error_mode='global', check_input_liveness=True)
                try:
                    self._results = original_inner(*self._static, *scalar_args)
                finally:
                    graph.capture_end()
            self._poisoned = False
            torch.cuda.synchronize(device)
            result_bytes = sum(stride_storage_bytes(tuple(t.shape), t.stride(), t.element_size()) for t in self._results)
            retained = storage_bytes + self._pool_bytes(graph.pool())
            require(retained + result_bytes <= MAX_RETAINED_AND_RESULT_BYTES,
                'Actual private pool/static/fresh result256MiB cap exceeded')
            self._key = metadata
            self.readout = {'mode': 'unqualified_one_key_graph', 'static_stride_extent_bytes': storage_bytes,
                'actual_setup_seconds': time.monotonic() - setup_started,
                'actual_private_pool_bytes': retained - storage_bytes, 'fresh_result_clone_bytes': result_bytes,
                'retained_plus_one_result_clone_bytes': retained + result_bytes,
                'setup_scope': 'Clone/warmup/capture/synchronization/accounting; separately charged before replay timing',
                'GPU_capture_or_replay_qualified': False, 'transient_workspace_peak_qualified': False}

    def run(self, query, key, value, dy, q_start, k_start, window, scaling):
        if not self.enabled:
            return original_inner(query, key, value, dy, q_start, k_start, window, scaling)
        require(not self._poisoned, 'Failed capture object is poisoned; owning isolated process must exit')
        # This installed public guard refuses an already active CPU save hook.
        with torch.autograd.graph.disable_saved_tensors_hooks('GPU-only graph refuses active saved-tensor hooks'):
            metadata, storage_bytes = exact_key(query, key, value, dy, q_start, k_start, window, scaling)
            require(query.device.type == 'cuda', 'Enabled graph requires actual admitted CUDA operands')
            require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
                and torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled(), 'Strict original COMMON required')
            inputs, scalar_args = (query, key, value, dy), (q_start, k_start, window, scaling)
            try:
                if self._graph is None: self._capture(inputs, scalar_args, metadata, storage_bytes)
                require(self._key == metadata, 'One exact shape/stride/dtype/device/start/window/scaling key; clear first')
                with torch.cuda.device(query.device):
                    for static, actual in zip(self._static, inputs): static.copy_(actual)
                    self._graph.replay()
                    # GPU-only clones outside capture prevent replay overwriting consumers.
                    return tuple(torch.empty_strided(result.shape, result.stride(), dtype=result.dtype,
                        device=result.device).copy_(result.detach()) for result in self._results)
            except Exception:
                if not self._poisoned: self.clear()
                raise

    def clear(self):
        require(not self._poisoned, 'Failed capture may retain unsafe stream state; refuse guessed cleanup')
        if self._device is None: return {'program_references_cleared': True, 'GPU_touched': False}
        with torch.cuda.device(self._device):
            torch.cuda.synchronize(self._device)
            if self._graph is not None:
                self._retired_pool = self._graph.pool(); self._graph.reset()
            self._graph = self._key = None
            self._static = self._results = ()
            remaining = self._pool_bytes(self._retired_pool) if self._retired_pool is not None else 0
            return {'program_references_cleared': True, 'retired_pool_reserved_bytes': remaining,
                'driver_VRAM_reclaimed_claimed': False, 'global_empty_cache_called': False}
