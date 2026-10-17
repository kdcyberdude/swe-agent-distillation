"""Private duration/observation seams around the maintained BMM SFT recipe."""
import inspect
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import small_sft_run as base


def render(function, seams, extra=None):
    original = inspect.getsource(function)
    changed = original
    for before, after in seams:
        if changed.count(before) != 1:
            raise ValueError('Unique instrumentation seam required: '+before)
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Instrumentation source inverse failed')
    scope = {**function.__globals__, **(extra or {})}
    exec(compile(changed, str(__file__)+':'+function.__name__, 'exec'), scope)
    return scope[function.__name__]


def observe(torch, dist, parameters, names, output, rank, repetition, start, stop=None):
    if stop is None:
        if repetition == 0:
            from safetensors.torch import save_file
            if rank == 0:
                initial = {n.removeprefix('module.').removeprefix('text_model.').removesuffix('.weight'):
                           p.detach().cpu().contiguous() for n,p in zip(names,parameters)}
                save_file(initial, str(output/'initial-adapter.safetensors'))
        if repetition == 1:
            if rank == 0:
                (output/'pm-request-0.json').write_text(json.dumps(dict(action='start',block=0)))
                deadline = time.monotonic()+90
                while not (output/'pm-release-0.json').exists():
                    if time.monotonic()>deadline:
                        raise TimeoutError('Native collector startup')
                    time.sleep(.05)
            dist.barrier()
            clock = [time.monotonic() if rank == 0 else None]
            dist.broadcast_object_list(clock, src=0, device=torch.device('cuda',rank))
            observe.t0 = clock[0]
            if rank == 0:
                (output/'measurement-clock.json').write_text(json.dumps(dict(start=clock[0],end=clock[0]+900)))
        return False
    row = dict(update=repetition, warmup=repetition==0,
               start=start['monotonic_seconds'],end=stop['monotonic_seconds'])
    with (output/f'rank{rank}.intervals.jsonl').open('a') as stream:
        stream.write(json.dumps(row)+'\n')
    if repetition:
        stop_flag=[time.monotonic()-observe.t0>=900 if rank == 0 else None]
        dist.broadcast_object_list(stop_flag,src=0,device=torch.device('cuda',rank))
        return stop_flag[0]
    return False


def main():
    original_load = base.load
    def selected(path, name):
        module = original_load(path,name)
        if path.name == 'sft.py':
            module.main = render(module.main, [
                ('        start = energy.snapshot()\n',
                 '        _observe(torch, dist, parameters, parameter_names, args.output, rank, repetition, None)\n        start = energy.snapshot()\n'),
                ('    if varying:\n        for hook in hooks:\n',
                 '        if _observe(torch, dist, parameters, parameter_names, args.output, rank, repetition, start, stop):\n            break\n    args.repeats = len(rows) - 1\n    if varying:\n        for hook in hooks:\n')], {'_observe':observe})
        return module
    wrapped = render(base.main, [
        ('not 1 <= args.repeats <= 32','not 1 <= args.repeats <= 1000'),
        ('output_budget = 2**30','output_budget = 4 * 2**30'),
        ('signal.alarm(180 + 40 * (args.repeats - 1))','signal.alarm(1320)')], {'load':selected})
    wrapped()


if __name__=='__main__':
    main()
