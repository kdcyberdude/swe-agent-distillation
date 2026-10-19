"""Two receives queue before the first H2D event exists: reuse must wait."""
from types import SimpleNamespace

import torch

from test_small_sft_head_pair_host_relay import setup


def test_queued_same_shape_receive_waits_for_previous_h2d_before_gloo_overwrite(monkeypatch):
    pairs, events, _, _ = setup(monkeypatch)
    receiver, sender = pairs[0], pairs[2]
    original = receiver.dist.irecv
    def receive(*args, **kwargs):
        work = original(*args, **kwargs)
        def wait():
            result = work.wait()
            events.append(('Gloo_received', kwargs['tag']))
            return result
        return SimpleNamespace(wait=wait)
    receiver.dist.irecv = receive
    targets = [torch.empty(1, 7, 1, 4) for _ in range(2)]
    values = [torch.full_like(targets[0], value) for value in (11., 29.)]
    # Both main-thread submissions happen while the first progress worker is
    # blocked in Gloo, so input_done is still empty at submission time.
    requests = [receiver.receive(value) for value in targets]
    assert not receiver.input_done
    first_send = sender.send(values[0])
    assert requests[0].wait() and first_send.wait()
    first_done = receiver.input_done[(tuple(targets[0].shape), targets[0].dtype)]
    second_send = sender.send(values[1])
    assert requests[1].wait() and second_send.wait()
    assert all(torch.equal(a, b) for a, b in zip(values, targets))
    assert events.index(('sync', first_done)) < events.index(('Gloo_received', 1))
    for pair in pairs.values():pair.close()
    assert all(pair.closed for pair in pairs.values()) and not torch.cuda.is_initialized()
