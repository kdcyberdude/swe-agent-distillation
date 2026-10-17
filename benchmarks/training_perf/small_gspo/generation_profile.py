"""Bounded diagnostic prefill/decode timing; never a throughput qualification."""
from contextlib import contextmanager
import time


class Observer:
    def __init__(self, torch, model, output, result, *, trace=False):
        self.torch, self.model, self.output = torch, model, output
        self.trace = trace
        self.records = result.setdefault('generation_profiles', [])

    @contextmanager
    def capture(self, step, response_start):
        # One complete G8 group after the first warmup update. No events or
        # hooks survive into any later generation or learner call.
        if step != 1:
            yield
            return
        calls, pending = [], []
        profiler = None
        row = dict(step=step + 1, response_start=response_start, calls=[], closed=False)
        self.records.append(row)

        def before(module, args, kwargs):
            value = kwargs.get('input_ids')
            if value is None:
                value = kwargs.get('inputs_embeds')
            if value is None and args:
                value = args[0]
            if value is None or pending:
                raise ValueError('Expected one non-nested generation model call')
            start = self.torch.cuda.Event(enable_timing=True)
            stop = self.torch.cuda.Event(enable_timing=True)
            start.record()
            pending.append((dict(phase='prefill' if value.shape[1] > 1 else 'decode',
                batch=value.shape[0], query_tokens=value.shape[1], host_start=time.monotonic()), start, stop))

        def after(module, args, kwargs, value):
            record, start, stop = pending.pop()
            stop.record()
            record['host_seconds'] = time.monotonic() - record.pop('host_start')
            calls.append((record, start, stop))
            if profiler is not None:
                profiler.step()

        def export(profile):
            stem = self.output / 'generation-prefill-decode'
            profile.export_chrome_trace(str(stem.with_suffix('.trace.json')))
            stem.with_suffix('.profile.txt').write_text(profile.key_averages().table(
                sort_by='self_cuda_time_total', row_limit=60))
            row['trace'] = str(stem.with_suffix('.trace.json'))

        hooks = []
        try:
            if self.trace and response_start == 0:
                profiler = self.torch.profiler.profile(
                    activities=[self.torch.profiler.ProfilerActivity.CPU,
                                self.torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True,
                    schedule=self.torch.profiler.schedule(wait=0, warmup=0, active=17, repeat=1),
                    on_trace_ready=export)
                profiler.__enter__()
            hooks = [self.model.register_forward_pre_hook(before, with_kwargs=True),
                     self.model.register_forward_hook(after, with_kwargs=True)]
            yield
            row['closed'] = True
        finally:
            for hook in hooks:
                hook.remove()
            if profiler is not None:
                profiler.__exit__(None, None, None)
            self.torch.cuda.synchronize()
            row['calls'] = [dict(record, cuda_seconds=start.elapsed_time(stop) / 1000)
                            for record, start, stop in calls]
            row['scope'] = 'Diagnostic CUDA stream spans include launch gaps; traced calls include profiler overhead'
