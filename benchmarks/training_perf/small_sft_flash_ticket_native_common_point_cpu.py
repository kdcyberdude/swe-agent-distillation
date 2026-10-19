"""Prove original controls bypass tickets and candidate scopes restore ownership."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import small_sft_flash_ticket_native_common_point_binding as binding
import small_sft_flash_ticket_native_common_point_run as worker
from small_sft_flash_ticket_common_point_cpu import Status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert not torch.cuda.is_initialized()
    spec = importlib.util.spec_from_file_location('private_native_ticket_provider', binding.__file__)
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    assert private.binding is binding.binding and private.configure is binding.configure
    native_calls, ticket_calls, modes = [], [], []
    def operation(*values, **options):
        native_calls.append(values)
        return ['native_dq', 'native_dk', 'native_dv']
    def backward(*values):
        ticket_calls.append(values)
        return ['ticket_dq', 'ticket_dk', 'ticket_dv', Status([152, 0])]
    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(
        _flash_attention_backward=SimpleNamespace(default=operation))),
        are_deterministic_algorithms_enabled=lambda:False,
        cuda=SimpleNamespace(current_device=lambda:0,
            get_device_properties=lambda _:SimpleNamespace(multi_processor_count=128)))
    operands = (object(), SimpleNamespace(shape=(1, 65, 8, 256)), *[object() for _ in range(4)])
    values = (*operands, None, None, 65, 65, 0., True, object(), object())
    options = dict(scale=1., window_size_left=511, window_size_right=0)
    old_library, old_parent = binding.ordered._library, binding.parent.binding
    old_active = binding.parent.shadow._active
    old_mode, old_candidate = binding.staging.LocalDeterministic, binding.parent.shadow.candidate_scope
    @contextmanager
    def original_candidate(*unused, **options):
        yield dict(original_candidate=True)
    binding.parent.shadow.candidate_scope = original_candidate
    binding.ordered._library = SimpleNamespace(backward=backward)
    try:
        for failure in (False, True):
            directory = args.output/('exception' if failure else 'normal')
            directory.mkdir()
            @contextmanager
            def parent(*unused, **options):
                stats = dict(deterministic_local_backwards=0, saved=545, reused=545)
                mode = binding.staging.LocalDeterministic(fake, stats)
                modes.append(mode)
                point = dict(comparisons={'candidate':dict(local=dict(passed=True), reduced=dict(passed=True))})
                active = SimpleNamespace(output=directory, rank=0, steps={0:dict(comparisons={
                    **point['comparisons'], 'native_repeat':point['comparisons']['candidate']}), 1:point, 2:point})
                binding.parent.shadow._active = active
                try:
                    with mode:
                        yield {}
                finally:
                    (directory/'rank0.host-cache-control.json').write_text(json.dumps(dict(complete=True)))
                    binding.parent.shadow._active = old_active
            binding.parent.binding = parent
            try:
                with private.binding(fake, None):
                    for _ in range(112):
                        assert modes[-1].__torch_dispatch__(operation, (), values, options)[0] == 'native_dq'
                    for index in range(3):
                        with binding.parent.shadow.candidate_scope() as state:
                            assert state['original_candidate']
                            current = torch.utils._python_dispatch._get_current_dispatch_mode()
                            assert isinstance(current, binding.ordered.TicketMode)
                            for _ in range(28):
                                assert current.__torch_dispatch__(operation, (), values, options)[0] == 'ticket_dq'
                            if failure and index == 2:
                                raise ValueError('worker failure')
            except ValueError as error:
                assert failure and str(error) == 'worker failure'
            else:
                assert not failure
            assert binding.staging.LocalDeterministic is old_mode
            assert binding.parent.shadow.candidate_scope is original_candidate
            report = json.loads((directory/'rank0.host-cache-control.json').read_text())
            assert report['native_local_backwards'] == 112 and report['ticket_calls'] == 84
            assert report['counts_passed'] and report['all_ticket_statuses_passed']
            assert report['ticket_mode_restored'] and report['candidate_scope_restored']
    finally:
        binding.ordered._library, binding.parent.binding = old_library, old_parent
        binding.parent.shadow._active = old_active
        binding.staging.LocalDeterministic, binding.parent.shadow.candidate_scope = old_mode, old_candidate
    assert len(native_calls) == 224 and len(ticket_calls) == 168
    assert worker.source().count('small_sft_flash_ticket_native_common_point_binding') == 2
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,
        original_native_controls=112, ordered_candidate_calls=84,
        exact_private_loader_owner=True, candidate_only_dispatch=True,
        scopes_restored_on_success_and_exception=True, worker_source_inverse=True,
        CUDA_initialized=False, scope='CPU role/dispatch/ownership proof only; actual original-native '
        'versus ordered-candidate full-model gradients and resources remain unproved.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
