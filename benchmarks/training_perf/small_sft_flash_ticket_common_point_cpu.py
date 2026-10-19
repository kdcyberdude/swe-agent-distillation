"""CPU dispatch contract and independent status checks; no CUDA initialization."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import small_sft_flash_ticket_common_point_binding as binding
import small_sft_flash_ticket_common_point_run as worker


class Status:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert not torch.cuda.is_initialized()
    operation = object()
    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(
        _flash_attention_backward=SimpleNamespace(default=operation))),
        are_deterministic_algorithms_enabled=lambda:False)
    pending, calls = [], []
    def backward(*values):
        calls.append(values)
        return ['dq', 'dk', 'dv', Status([8*((65+31)//32)+128, 0])]
    stats = dict(deterministic_local_backwards=0)
    mode = binding.TicketMode(fake, stats, SimpleNamespace(backward=backward), pending)
    operands = (object(), SimpleNamespace(shape=(1, 65, 8, 256)), *[object() for _ in range(4)])
    values = (*operands, None, None, 65, 65, 0., True, object(), object())
    options = dict(scale=1., window_size_left=511, window_size_right=0)
    assert mode.__torch_dispatch__(operation, (), values, options) == ['dq', 'dk', 'dv']
    assert calls == [operands] and stats['deterministic_local_backwards'] == 1
    assert binding.validate(pending, 128)[1]
    for bad in [dict(options, scale=.5), dict(options, window_size_left=512)]:
        try:
            mode.__torch_dispatch__(operation, (), values, bad)
        except AssertionError:
            pass
        else:
            raise AssertionError('Changed attention semantics accepted')
    assert len(calls) == 1
    assert mode.__torch_dispatch__(lambda x:x+1, (), (2,), {}) == 3
    assert not binding.validate([], 128)[1]
    assert not binding.validate([(65, Status([152, 1]))], 128)[1]
    assert not binding.validate([(65, Status([151, 0]))], 128)[1]
    assert worker.source().count('small_sft_flash_ticket_common_point_binding') == 2
    assert binding.staging.LocalDeterministic is not binding.TicketMode
    spec = importlib.util.spec_from_file_location('private_ticket_provider', binding.__file__)
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    assert private.binding is binding.binding and private.configure is binding.configure
    fake.cuda = SimpleNamespace(current_device=lambda:0,
        get_device_properties=lambda _:SimpleNamespace(multi_processor_count=128))
    old_parent, old_library = binding.parent.binding, binding._library
    old_mode, old_active = binding.staging.LocalDeterministic, binding.parent.shadow._active
    binding._library = SimpleNamespace(backward=backward)
    try:
        for failure in (False, True):
            directory = args.output/('exception' if failure else 'normal')
            directory.mkdir()
            @contextmanager
            def fake_parent(*unused, **options):
                binding.parent.shadow._active = SimpleNamespace(output=directory, rank=0)
                try:
                    yield {}
                finally:
                    (directory/'rank0.host-cache-control.json').write_text(json.dumps(dict(
                        complete=True, scope='original native strict deterministic local backward only.')))
                    binding.parent.shadow._active = old_active
            binding.parent.binding = fake_parent
            try:
                with private.binding(fake, None):
                    temporary = binding.staging.LocalDeterministic(fake, dict(deterministic_local_backwards=0))
                    for _ in range(196):
                        temporary.__torch_dispatch__(operation, (), values, options)
                    if failure:
                        raise ValueError('original worker failure')
            except ValueError as error:
                assert failure and str(error) == 'original worker failure'
            else:
                assert not failure
            assert binding.staging.LocalDeterministic is old_mode
            report = json.loads((directory/'rank0.host-cache-control.json').read_text())
            assert report['ticket_calls'] == 196 and report['all_ticket_statuses_passed']
            assert report['ticket_mode_restored'] and not report['strict_Torch_determinism']
    finally:
        binding.parent.binding, binding._library = old_parent, old_library
        binding.parent.shadow._active = old_active
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,
        original_six_operands_preserved=True, semantics_rejected=True,
        status_failure_and_incomplete_queue_rejected=True, other_ops_unchanged=True,
        worker_source_inverse=True, CUDA_initialized=False,
        mode_owner_restored_on_success_and_exception=True,
        private_loader_uses_canonical_configured_owner=True,
        scope='CPU dispatch/status/worker composition only. Real six-rank common-weight '
              'gradients, memory quotas, zero retries and full cleanup remain unproved.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
