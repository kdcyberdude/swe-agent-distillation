"""Diagnostic original-world BF16 averaging against the same-input FP64 mean."""
import os
from pathlib import Path
import sys

from small_sft_peer_pipeline_native import NativeLoop as OriginalLoop


def metric(torch, actual, reference):
    actual, reference = actual.double(), reference.double()
    error = actual-reference
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
    if not finite:
        return dict(finite=False, passed=False, relative_L2=None,
                    max_error_over_reference_peak=None, maximum_absolute_error=None, reference_norm=None)
    norm, peak = float(reference.norm()), float(reference.abs().max())
    error_norm, maximum = float(error.norm()), float(error.abs().max())
    relative = error_norm/norm if norm else (0. if error_norm == 0 else None)
    peak_relative = maximum/peak if peak else (0. if maximum == 0 else None)
    return dict(finite=finite, relative_L2=relative, max_error_over_reference_peak=peak_relative,
                maximum_absolute_error=maximum, reference_norm=norm,
                passed=finite and relative is not None and relative <= .02
                and peak_relative is not None and peak_relative <= .20)


class NativeLoop(OriginalLoop):
    def __init__(self):
        super().__init__()
        self.gradient_checks = []

    def average(self, torch, dist, parameters):
        if self.averages:
            return super().average(torch, dist, parameters)
        from safetensors.torch import save_file
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import _allreduce_fut
        assert len(parameters) == 100 and dist.get_world_size() == 6
        local = torch.cat([p.grad.reshape(-1) for p in parameters])
        assert local.dtype == torch.bfloat16
        copies = [torch.empty_like(local) for _ in range(6)]
        dist.all_gather(copies, local)
        # The installed default DDP hook is an additional diagnostic comparator.
        native = _allreduce_fut(None, local.clone()).wait().cpu()
        reference = sum(part.cpu().double() for part in copies)/6
        del copies
        local = local.cpu()
        super().average(torch, dist, parameters)
        actual = torch.cat([p.grad.reshape(-1) for p in parameters]).cpu()
        rows, offset = [], 0
        for index, parameter in enumerate(parameters):
            end = offset+parameter.numel()
            rows.append(dict(parameter=index, shape=list(parameter.shape),
                native=metric(torch, native[offset:end], reference[offset:end]),
                candidate=metric(torch, actual[offset:end], reference[offset:end])))
            offset = end
        check = dict(world=6, dtype=str(actual.dtype), tensors=len(parameters), elements=offset,
                     caps=dict(relative_L2=.02, max_error_over_reference_peak=.20),
                     flat_native=metric(torch, native, reference),
                     flat_candidate=metric(torch, actual, reference), parameters=rows,
                     passed=all(row[name]['passed'] for row in rows for name in ('native','candidate')),
                     scope='Warmup only. Same represented local BF16 gradients gathered from all six ranks, FP64 mean; installed native default hook and candidate predivide/SUM. No changed clipping/optimizer or performance claim.')
        check['passed'] = check['passed'] and check['flat_native']['passed'] and check['flat_candidate']['passed']
        self.gradient_checks.append(check)
        output = Path(sys.argv[sys.argv.index('--output')+1])
        rank = os.environ.get('LOCAL_RANK','0')
        tensors = dict(local=local, candidate=actual, native_hook=native)
        if rank == '0':
            tensors['reference_FP64'] = reference
        save_file(tensors, str(output/f'rank{rank}.gradient-mean.safetensors'))
        if not check['passed']:
            raise RuntimeError('Original-world actual-gradient FP64 mean gate failed')
