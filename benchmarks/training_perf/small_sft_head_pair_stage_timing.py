"""Preallocated current-stream markers around unchanged paired execution."""
import time
from types import SimpleNamespace

from small_sft_head_pair_batched import HeadPair as Original


class Timer:
    def __init__(self, torch):
        # Four provider calls plus five request creations and five waits.
        self.events = [(torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True)) for _ in range(14)]
        for pair in self.events:
            for event in pair:
                event.record()
        self.anchor = None

    def start_sample(self, anchor, case, sample):
        self.anchor, self.case, self.sample = anchor, case, sample
        self.calls = []

    def call(self, label, function, *args):
        if self.anchor is None:
            return function(*args)
        slot = len(self.calls)
        begin, end = self.events[slot]
        started = time.monotonic_ns()
        begin.record()
        result = function(*args)
        end.record()
        self.calls.append((label, started, time.monotonic_ns()))
        return result

    def finish_sample(self):
        # The original end-event and device synchronization already completed.
        stages = []
        for (label, started, stopped), (begin, end) in zip(self.calls, self.events):
            stages.append(dict(label=label, host_ns=[started, stopped],
                               device_ms=[self.anchor.elapsed_time(begin),
                                          self.anchor.elapsed_time(end)]))
        self.anchor = None
        return dict(case=self.case, sample=self.sample, stages=stages)


class Wait:
    def __init__(self, timer, work, label):
        self.timer, self.work, self.label = timer, work, label

    def wait(self):
        return self.timer.call(self.label, self.work.wait)


class HeadPair(Original):
    def __init__(self, torch, dist, group, rank, own, partial):
        self.timer = Timer(torch)
        def tagged(provider, label):
            return SimpleNamespace(
                forward=lambda *args: self.timer.call(label+'.forward', provider.forward, *args),
                backward=lambda *args: self.timer.call(label+'.backward', provider.backward, *args))
        super().__init__(torch, dist, group, rank, tagged(own, 'own8'),
                         tagged(partial, 'local7' if rank == 2 else 'remote1'))

    def send(self, tensor):
        label = 'peer.send.'+str(tensor.numel()*tensor.element_size())
        work = self.timer.call(label, super().send, tensor)
        return Wait(self.timer, work, label+'.wait')

    def receive(self, tensor):
        label = 'peer.receive.'+str(tensor.numel()*tensor.element_size())
        work = self.timer.call(label, super().receive, tensor)
        return Wait(self.timer, work, label+'.wait')
