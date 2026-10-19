"""Fixed-tile, query-owned local attention VJP; actual-input diagnostic only."""
from contextlib import contextmanager
from functools import lru_cache
import gc
import statistics

from small_sft_flash_repeat import Probe as NativeProbe, Observer, deterministic, reference, metric, Y_LIMITS


OPTIONS = dict(BACKEND='TRITON', BLOCK_M=32, BLOCK_N=32,
               BLOCK_M1=16, BLOCK_N1=32, BLOCK_M2=32, BLOCK_N2=16,
               num_warps=8, num_stages=1, PRESCALE_QK=False,
               ROWS_GUARANTEED_SAFE=True, WRITE_DQ=True)


def local_mask(batch, head, query, key):
    return (query >= key) & (query-key < 512)


class Engine:
    def __init__(self, torch):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        import torch._inductor.config
        torch._inductor.config.compile_threads = 2
        self.torch = torch
        self.make_mask = create_block_mask
        self.compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)

    @lru_cache(maxsize=2)
    def block_mask(self, length, device):
        return self.make_mask(local_mask, 1, 1, length, length,
                              device=device, BLOCK_SIZE=128, _compile=True)

    def output(self, q, k, v):
        return self.compiled(q, k, v, block_mask=self.block_mask(q.shape[2], str(q.device)),
                             scale=1., enable_gqa=False, kernel_options=OPTIONS)

    def forward_backward(self, q, k, v, incoming):
        # Keep eight already-repeated KV heads and the original BF16 cast boundary.
        with self.torch.enable_grad():
            inputs = [x.detach().transpose(1, 2).requires_grad_() for x in (q, k, v)]
            output = self.output(*inputs)
            gradients = self.torch.autograd.grad(output, inputs, incoming.transpose(1, 2))
        return output.detach().transpose(1, 2), tuple(x.transpose(1, 2) for x in gradients)


class Probe(NativeProbe):
    def call(self, *args, **kwargs):
        # Reuse the validated argument and layout capture without re-running the
        # unchanged native repeat control during training.
        first = None
        def once(*values, **options):
            nonlocal first
            if first is None:
                first = self.original_operation(*values, **options)
            return first
        self.original_operation = self.original
        self.original = once
        try:
            return super().call(*args, **kwargs)
        finally:
            self.original = self.original_operation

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
        self.report.update(active_query_rows=len(oracle['indices']), key_reference_range=oracle['key_range'],
                           native=self.evaluate(oracle, self.native), kernel_options=OPTIONS,
                           native_Y=metric(torch, oracle['Y'], self.args[4].index_select(1, oracle['indices']), Y_LIMITS))
        self.persist()
        restored = []
        for value, layout in zip(self.args, self.layout):
            if layout is None or layout['device'] == 'cpu':
                restored.append(value)
            else:
                local = torch.empty_strided(layout['shape'], layout['stride'], dtype=value.dtype,
                                            device=torch.device('cuda', self.rank))
                local.copy_(value)
                restored.append(local)
        q, k, v = restored[1:4]
        incoming = restored[0]
        engine = Engine(torch)
        timings = {}
        candidate_outputs = []
        native_forward = torch.ops.aten._flash_attention_forward.default
        def native():
            forward = native_forward(q, k, v, None, None, q.shape[1], k.shape[1], 0., True,
                                     False, scale=1., window_size_left=511, window_size_right=0)
            backward = self.original(*restored, **self.kwargs)
            return forward[0], backward
        try:
            with deterministic(torch, True):
                # Compile once outside timed samples, under the same strict flags.
                warm = engine.forward_backward(q, k, v, incoming)
                del warm
            for label, fn, strict in [('native_before', native, False),
                                       ('flex', lambda: engine.forward_backward(q, k, v, incoming), True),
                                       ('native_after', native, False)]:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                samples = []
                with deterministic(torch, strict):
                    for index in range(5):
                        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        begin.record()
                        actual = fn()
                        end.record()
                        end.synchronize()
                        samples.append(begin.elapsed_time(end)/1000)
                        if label == 'flex' and index < 2:
                            candidate_outputs.append((actual[0].cpu(), tuple(x.cpu() for x in actual[1])))
                        del actual
                timings[label] = dict(seconds=samples, median_seconds=statistics.median(samples),
                                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
                self.report['timings'] = timings
                self.persist()
            self.report.update(candidate=self.evaluate(oracle, candidate_outputs[0][1]),
                candidate_Y=metric(torch, oracle['Y'], candidate_outputs[0][0].index_select(1, oracle['indices']), Y_LIMITS),
                candidate_repeat_byte_exact={name: torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                    for name, a, b in zip(('Y', 'dQ', 'dK', 'dV'),
                        (candidate_outputs[0][0], *candidate_outputs[0][1]),
                        (candidate_outputs[1][0], *candidate_outputs[1][1]))}, complete=True, restored=True,
                qualification='Full natural-T repeated-8-head local512 forward and all four VJP products, actual first-local33 Q/K/V/G. '
                              'FP64 full gradient support and every outside-support coordinate; original precision caps. '
                              'Forward+backward timing after model teardown, compilation excluded; no training/backend/MFU promotion or tensor binary.')
        except Exception as error:
            self.report.update(failed=type(error).__name__+': '+str(error), complete=False, restored=True)
            raise
        finally:
            self.persist()


@contextmanager
def binding(torch, *, rank, output):
    original = torch.ops.aten._flash_attention_backward.default
    probe = Probe(torch, original, rank, output)
    # Keep all unrelated ATen dispatches and the native packet unchanged.
    with Observer(original, probe):
        yield probe
    probe.finish()
