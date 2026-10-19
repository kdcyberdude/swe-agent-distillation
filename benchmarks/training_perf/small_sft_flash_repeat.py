"""Repeat one actual local backward; test deterministic mode after model teardown."""
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import statistics

from torch.utils._python_dispatch import TorchDispatchMode

from small_sft_late_storage_gradients import compare


GRAD_LIMITS = dict(relative_L2=.02, max_error_over_reference_peak=.20)
Y_LIMITS = dict(relative_L2=.01, max_error_over_reference_peak=.10)


@contextmanager
def deterministic(torch, enabled):
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(enabled, warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)


def reference(torch, query, key, value, incoming, *, window=512):
    """FP64 exact softmax VJP, storing only the mathematical nonzero support."""
    indices = incoming.ne(0).any(dim=(-1, -2)).reshape(-1).nonzero().flatten()
    assert indices.numel() > 0 and query.shape[0] == 1
    start = max(0, int(indices.min())-window+1)
    stop = int(indices.max())+1
    heads, dim = query.shape[-2:]
    dq = torch.zeros((1, len(indices), heads, dim), dtype=torch.float64)
    dk = torch.zeros((1, stop-start, heads, dim), dtype=torch.float64)
    dv = torch.zeros_like(dk)
    y = torch.zeros_like(dq)
    for row, position in enumerate(indices.tolist()):
        low, high = max(0, position-window+1), position+1
        q = query[0, position].double()
        k = key[0, low:high].permute(1, 0, 2).double()
        v = value[0, low:high].permute(1, 0, 2).double()
        g = incoming[0, position].double()
        score = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1)
        probability = score.softmax(-1)
        dp = torch.bmm(v, g.unsqueeze(-1)).squeeze(-1)
        ds = probability*(dp-(probability*dp).sum(-1, keepdim=True))
        y[0, row] = torch.bmm(probability.unsqueeze(1), v).squeeze(1)
        dq[0, row] = torch.bmm(ds.unsqueeze(1), k).squeeze(1)
        dk[0, low-start:high-start] += (ds.unsqueeze(-1)*q.unsqueeze(1)).permute(1, 0, 2)
        dv[0, low-start:high-start] += (probability.unsqueeze(-1)*g.unsqueeze(1)).permute(1, 0, 2)
    return dict(indices=indices, key_range=(start, stop), Y=y, dQ=dq, dK=dk, dV=dv)


def metric(torch, ref, actual, limits):
    result = compare(torch, ref.double(), actual.double())
    result['passed'] = all(result[key] <= value for key, value in limits.items())
    result['limits'] = limits
    return result


class Probe:
    def __init__(self, torch, original, rank, output):
        self.torch, self.original, self.rank, self.output = torch, original, rank, Path(output)
        self.selected = rank in (0, 2)
        self.args = None
        self.report = dict(rank=rank, selected=self.selected, captured=False, complete=False)

    def persist(self):
        (self.output/f'rank{self.rank}.flash-repeat.json').write_text(json.dumps(self.report, indent=2, allow_nan=False)+'\n')

    def call(self, *args, **kwargs):
        output = self.original(*args, **kwargs)
        if not self.selected or self.args is not None:
            return output
        torch = self.torch
        assert len(args) == 14 and args[10] == 0. and args[11] is True
        assert kwargs == dict(scale=1., window_size_left=511, window_size_right=0)
        assert args[1].shape[0] == 1 and args[1].shape[-2:] == (8, 256)
        assert not torch.are_deterministic_algorithms_enabled()
        # Save represented values in RAM, including original layout/device tags.
        self.layout = [dict(shape=list(x.shape), stride=list(x.stride()), device=x.device.type)
                       if isinstance(x, torch.Tensor) else None for x in args]
        self.args = tuple(x.detach().cpu() if isinstance(x, torch.Tensor) else x for x in args)
        self.kwargs = dict(kwargs)
        self.native = tuple(x.detach().cpu() for x in output)
        repeated = self.original(*args, **kwargs)
        self.repeated = tuple(x.detach().cpu() for x in repeated)
        del repeated
        self.report.update(captured=True, input_layout=self.layout,
                           scope='First local backward in native warm update, following global layer34; same native inputs repeated once.')
        self.persist()
        return output

    def evaluate(self, oracle, values):
        torch = self.torch
        start, stop = oracle['key_range']
        rows = {}
        for name, value in zip(('dQ', 'dK', 'dV'), values):
            selected = value.index_select(1, oracle['indices']) if name == 'dQ' else value[:, start:stop]
            assert torch.isfinite(value).all()
            outside = int(value.count_nonzero())-int(selected.count_nonzero())
            check = metric(torch, oracle[name], selected, GRAD_LIMITS)
            check.update(outside_reference_support_nonzeros=outside)
            check['passed'] = check['passed'] and outside == 0
            rows[name] = check
        return dict(passed=all(row['passed'] for row in rows.values()), gradients=rows)

    def finish(self):
        if not self.selected:
            self.report.update(complete=True, restored=True)
            self.persist()
            return
        assert self.args is not None
        torch = self.torch
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.report['allocated_after_model_bytes'] = torch.cuda.memory_allocated()
        oracle = reference(torch, self.args[1], self.args[2], self.args[3], self.args[0])
        assert len(oracle['indices']) <= (436 if self.rank == 0 else 47)
        self.report.update(active_query_rows=len(oracle['indices']), key_reference_range=oracle['key_range'],
            native=self.evaluate(oracle, self.native), native_repeat=self.evaluate(oracle, self.repeated),
            native_repeat_byte_exact={name: torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                for name, a, b in zip(('dQ', 'dK', 'dV'), self.native, self.repeated)},
            native_Y=metric(torch, oracle['Y'], self.args[4].index_select(1, oracle['indices']), Y_LIMITS))
        self.persist()
        restored = []
        for value, layout in zip(self.args, self.layout):
            if layout is None:
                restored.append(value)
            elif layout['device'] == 'cpu':
                restored.append(value)
            else:
                local = torch.empty_strided(layout['shape'], layout['stride'], dtype=value.dtype,
                                            device=torch.device('cuda', self.rank))
                local.copy_(value)
                restored.append(local)
        timings = {}
        deterministic_outputs = []
        for label, enabled in (('native_before', False), ('deterministic', True), ('native_after', False)):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            seconds = []
            with deterministic(torch, enabled):
                for index in range(5):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    actual = self.original(*restored, **self.kwargs)
                    end.record()
                    end.synchronize()
                    seconds.append(start.elapsed_time(end)/1000)
                    if label == 'deterministic' and index < 2:
                        deterministic_outputs.append(tuple(x.detach().cpu() for x in actual))
                    del actual
            timings[label] = dict(seconds=seconds, median_seconds=statistics.median(seconds),
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved())
            self.report['timings'] = timings
            self.persist()
        self.report.update(deterministic=self.evaluate(oracle, deterministic_outputs[0]),
            deterministic_repeat_byte_exact={name: torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                for name, a, b in zip(('dQ', 'dK', 'dV'), *deterministic_outputs)},
            complete=True, restored=True, limits=dict(gradient=GRAD_LIMITS, Y=Y_LIMITS),
            qualification='Actual retained-in-RAM first-local33 inputs and incoming gradient. Full nonzero-support FP64 reference; '
                          'every outside-reference gradient coordinate verified zero. Native/deterministic backward cost only '
                          'after model teardown, preserving input layouts. No new model/gradient/input binary or end-to-end/MFU claim.')
        self.persist()


class Observer(TorchDispatchMode):
    def __init__(self, operation, probe):
        self.operation, self.probe = operation, probe

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op is self.operation:
            return self.probe.call(*args, **(kwargs or {}))
        return op(*args, **(kwargs or {}))


@contextmanager
def binding(torch, *, rank, output):
    original = torch.ops.aten._flash_attention_backward.default
    probe = Probe(torch, original, rank, output)
    with Observer(original, probe):
        yield probe
    probe.finish()
