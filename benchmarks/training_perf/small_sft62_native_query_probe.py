"""Actual Torch-event/native-driver interoperability while Python holds its GIL."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import time

import small_sft62_native_completion as native


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extension', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = Path(__file__).with_name('research')/'small_sft20_completion_observer.py'
    spec = importlib.util.spec_from_file_location('native_query_original', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    module = native.load(a.extension)
    sleep = ctypes.PyDLL(None).usleep  # PyDLL retains the GIL for this CPU-only delay.
    sleep.argtypes, sleep.restype = [ctypes.c_uint], ctypes.c_int
    x = torch.randn(4096,4096,device='cuda',dtype=torch.bfloat16)
    w = torch.randn_like(x)
    y = torch.empty_like(x)
    for _ in range(4):
        torch.mm(x,w,out=y)
    torch.cuda.synchronize()
    cases = []
    for repetition in range(3):
        watch = module.Watch(.002,16)
        python = original.CompletionObserver(enabled=True, interval_seconds=.002, maximum_events=16)
        event = torch.cuda.Event(enable_timing=True)
        for _ in range(32):
            torch.mm(x,w,out=y)
        before = time.monotonic_ns()
        event.record()
        after = time.monotonic_ns()
        index = watch.add(int(event.cuda_event), before, after)
        python.submit(event, before_record_ns=before, after_record_ns=after, metadata=dict(test=repetition))
        held_before = time.monotonic_ns()
        if sleep(250000) != 0:
            raise RuntimeError('Controlled GIL-hold delay failed')
        held_after = time.monotonic_ns()
        values = watch.snapshot([index])[0]
        lower, upper, first, last_before, last_after, gap, count, not_ready, error = values
        duplicate_rejected = False
        try:
            watch.add(int(event.cuda_event), before, after)
        except ValueError:
            duplicate_rejected = True
        watch.close(.5)
        old = python.close(drain_seconds=.5)
        row = old['records'][0]
        diagnostics = dict(repetition=repetition, native_values=list(values),
            record_before_ns=before, record_after_ns=after, held_before_ns=held_before,
            held_after_ns=held_after, original_row=row, duplicate_rejected=duplicate_rejected,
            minimum_GIL_hold_end_ns=held_before+250000000,
            original_stopped=old['observer_stopped'], event_ready=event.query())
        (a.output/f'case{repetition}.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        if (error or not duplicate_rejected or count < 2 or not_ready < 1
                or not before <= lower <= last_before <= last_after == upper < held_before+250000000
                or not first <= last_before or not row['completion_upper_ns']
                or row['completion_upper_ns'] < held_before+250000000 or not old['observer_stopped']
                or not event.query()):
            raise ValueError('Native actual-query/GIL/lifetime bound failed')
        cases.append(dict(repetition=repetition, record_before_ns=before, record_after_ns=after,
            GIL_hold_before_ns=held_before, GIL_hold_after_ns=held_after,
            native_completion_lower_ns=lower, native_completion_upper_ns=upper,
            native_query_count=count, native_not_ready_count=not_ready, native_maximum_query_gap_ns=gap,
            original_completion_upper_ns=row['completion_upper_ns'], duplicate_event_rejected=True))
    stats = torch.cuda.memory_stats()
    if stats['num_ooms'] or stats['num_alloc_retries'] or stats['reserved_bytes.all.peak'] > 2*2**30:
        raise ValueError('TwoGiB probe memory bound failed')
    report = dict(passed=True, GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],
        capability=list(torch.cuda.get_device_capability()), cases=cases,
        peak_reserved_bytes=stats['reserved_bytes.all.peak'], query_interval_seconds=.002,
        scope='Actual immutable Torch-recorded event queried from native driver thread with the existing selected context; host bounds advance under a controlled Python GIL hold. Diagnostic GEMMs only; no useful training or MFU claim.')
    (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, cases=len(cases), native_thread_queries_under_GIL=True)))
