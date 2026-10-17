"""CPU semantics and explicit stream ownership; actual CUDA remains a separate gate."""
from contextlib import contextmanager
import sys

import pytest
import torch

from benchmarks.training_perf import small_sft_offload_mlp_probe as probe
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load


class CPUCuda:
    def __init__(self):
        self.clock = 0
        self.waits = []
        self.current = self.Stream()

    def Event(self, **kwargs):
        cuda = self

        class Event:
            def record(self):
                cuda.clock += 1
                self.time = cuda.clock

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return other.time - self.time

        return Event()

    def Stream(self):
        cuda = self

        class Stream:
            def wait_event(self, event):
                cuda.waits.append((self, event))

        return Stream()

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous


class CPUTorch:
    def __init__(self):
        self.cuda = CPUCuda()

    def __getattr__(self, name):
        return getattr(torch, name)


@pytest.mark.parametrize('overlap', [False, True])
@pytest.mark.parametrize('length', [3, 13])
def test_ragged_changed_banks_native_VJP_and_slot_reuse_fences(overlap, length):
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    torch.manual_seed(728)
    weights = [torch.randn(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    for generation in range(2):
        x = torch.randn(1, length, 5, dtype=torch.bfloat16)
        incoming = torch.randn_like(x)
        bank = [tuple(fast.product(torch, part, w) for w in weights[:2]) for part in x.split(4, 1)]
        snapshots = [tuple(t.clone() for t in pair) for pair in bank]
        expected = fast.input_vjp(torch, x, incoming, *weights)
        fake = CPUTorch()
        actual, row = probe.restore_vjp(fake, fast, bank, incoming, weights,
                                         overlap=overlap, verify=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert all(torch.equal(t, old) for pair, saved in zip(bank, snapshots) for t, old in zip(pair, saved))
        assert row['restored_bytes'] == 2 * length * 11 * 2
        assert row['staging_bytes'] == 4 * min(length, 4) * 11 * 2
        default = fake.cuda.current_stream()
        transfer_waits = [event.time for stream, event in fake.cuda.waits if stream is not default]
        compute_ends = [end for _, end in row['VJP_intervals_ms']]
        # All interval coordinates are relative to the first event, whose fake time is 1.
        expected_waits = [1]
        for index in range(len(bank) - 1):
            if index >= 1:
                expected_waits.append(compute_ends[index - 1] + 1)
            if not overlap:
                expected_waits.append(compute_ends[index] + 1)
        assert transfer_waits == expected_waits


def test_pinned_budget_rejected_before_CUDA_and_probe_help(monkeypatch):
    x = torch.empty((1, 32768, 1), dtype=torch.bfloat16, device='meta')
    weight = torch.empty((32768, 1), dtype=torch.bfloat16, device='meta')
    with pytest.raises(ValueError, match='2 GiB'):
        probe.offload(torch, None, x, (weight, weight), 2048)
    monkeypatch.setattr(sys, 'argv', ['offload-probe', '--help'])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 0
