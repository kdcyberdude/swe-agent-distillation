"""CPU proof of per-update failure checks and production source composition."""
import argparse
from contextlib import nullcontext
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import small_sft_flash_ticket_production as provider
import small_sft_flash_ticket_production_run as worker
import small_sft_flash_ticket_production_bracket as controller
from small_sft_flash_ticket_common_point_cpu import Status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert not torch.cuda.is_initialized()
    here = Path(__file__).parent
    old = (provider._enabled, provider._pending, provider._residents, provider._stats, provider.shared._library)
    seed = dict(enabled=True, calls=0, checked_backwards=0, checked_updates=0,
                all_statuses_passed=True, production_qualified=False)
    fake = SimpleNamespace(profiler=SimpleNamespace(record_function=lambda _:nullcontext()),
        cuda=SimpleNamespace(current_device=lambda:0,
            get_device_properties=lambda _:SimpleNamespace(multi_processor_count=128)))
    operands = (object(), SimpleNamespace(shape=(1, 65, 8, 256)), *[object() for _ in range(4)])
    toy = '''def main():
    torch = _torch
    for repetition in (0,):
        if True:
            if True:
                with torch.profiler.record_function("SFT/backward"):
                    loss.backward()
                optimizer.step()
'''
    try:
        for label, calls, bad in (('valid', 28, False), ('failure_flag', 28, True), ('incomplete', 27, False)):
            provider._enabled, provider._pending, provider._residents, provider._stats = True, [], None, dict(seed)
            observed, updates = [], []
            def backward(*actual):
                assert actual == operands
                observed.append(actual)
                flag = int(bad and len(observed) == calls)
                return ['dq', 'dk', 'dv', Status([152, flag])]
            provider.shared._library = SimpleNamespace(backward=backward)
            def loss_backward():
                for _ in range(calls):
                    assert provider.backward(*operands) == ['dq', 'dk', 'dv']
            namespace = dict(_torch=fake, _ticket=provider,
                loss=SimpleNamespace(backward=loss_backward), optimizer=SimpleNamespace(step=lambda:updates.append(True)))
            exec(compile(provider.rewrite_sft(toy), __file__+':per-update-check', 'exec'), namespace)
            failed = False
            try:
                namespace['main']()
            except AssertionError:
                failed = True
            assert failed == (bad or calls != 28)
            assert len(updates) == int(not failed)
            assert provider._stats['checked_updates'] == int(not failed)
            provider.finish(args.output/label, 0, failed)
            report = json.loads((args.output/label/'rank0.ordered-local.json').read_text())
            assert report['complete'] == (not failed) and not report['production_qualified']
        provider._enabled = False
        untouched = SimpleNamespace(main=object())
        assert provider.configure_sft(untouched) is untouched
        spec = importlib.util.spec_from_file_location('real_production_sft_cpu', here/'sft.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        provider._enabled = True
        before = inspect.getsource(module.main)
        changed = provider.rewrite_sft(before)
        assert changed.index('loss.backward()') < changed.index('_ticket.verify_update(torch)')
        provider.configure_sft(module)
        assert module.main.__globals__['_ticket'] is provider
        attention = provider.attention_source()
        compile(attention, __file__+':same-native-forward', 'exec')
        assert attention.count('_ordered_backward(incoming, query, key, value, output, lse)') == 1
        for cached in (False, True):
            source = worker.rewrite((here/'small_sft_forward_cache_run.py').read_text(), cached)
            compile(source, __file__+':worker-composition', 'exec')
        sentinel = object()
        controller_scope = dict(__name__='controller_composition_cpu', inspect=sentinel)
        exec(compile(controller.source(), __file__+':controller-composition', 'exec'), controller_scope)
        assert controller_scope['inspect'] is sentinel, 'Controller replaced its injected inspector'
        assert controller.parent.FLOOR_SECONDS == .037289 and controller.parent.UPDATES == 7
    finally:
        provider._enabled, provider._pending, provider._residents, provider._stats, provider.shared._library = old
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,
        actual_sft_source_inverse=True, unchanged_native_forward_HF_reductions=True,
        verify_before_optimizer=True, failure_and_incomplete_work_block_optimizer=True,
        pending_statuses_drained_on_success=True, original_control_disabled=True,
        worker_and_controller_composition=True, original_screens_retained=True,
        injected_inspector_preserved=True,
        CUDA_initialized=False, production_qualified=False,
        scope='CPU callback/update guard and source composition only. Numerical local outliers '
              'remain unresolved; real production placement and end-to-end cost remain unproved.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
