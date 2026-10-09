"""Held all-six current SFT profile; native arithmetic and DDP stay unchanged."""
import inspect
import json
import os
from pathlib import Path
import time

import e2b_sft_av_cache_profile_resume_20261008 as selected

profile = selected.profile
HERE, ROOT = profile.HERE, profile.ROOT
PREP = HERE / 'e2b_sft_current_avcache_causal_profile_resume_20261009_preparation_v1.json'
ADMITTED = HERE / 'e2b_sft_current_avcache_causal_profile_resume_20261009_admitted_plan_v1.json'
PROFILE_RANKS = tuple(range(6))

# Keep every original arithmetic statement. Only observation scopes and export
# placement change; the profiler now covers checks, Adam and final synchronization.
SFT_PATCHES = (
    ('        profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)\n',
     '        profiled = args.profile and repetition == args.profile_repetition\n'),
    ('        profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,\n',
     '        _critical_registry = _critical_install(policy, torch, arithmetic, repetition, rank) if profiled else None\n'
     '        profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,\n'),
    ('        with profile as prof, observation if repetition == 0 else nullcontext():\n',
     '        prof = profile.__enter__()\n'
     '        if profiled:\n            _causal_mark(_critical_registry, "profile_begin", calibrate=True)\n'
     '        with observation if repetition == 0 else nullcontext():\n'),
    ('                with storage, torch.profiler.record_function("SFT/forward"):\n',
     '                if profiled:\n                    _causal_mark(_critical_registry, "forward_begin")\n'
     '                with storage, torch.profiler.record_function("SFT/forward"):\n'),
    ('                    loss = -logprobs.sum() * world / data["global_target_tokens"]\n                torch.cuda.synchronize()\n',
     '                    loss = -logprobs.sum() * world / data["global_target_tokens"]\n'
     '                if profiled:\n                    _causal_mark(_critical_registry, "forward_enqueued")\n'
     '                torch.cuda.synchronize()\n'),
    ('                with torch.profiler.record_function("SFT/backward"):\n                    loss.backward()\n                torch.cuda.synchronize()\n',
     '                if profiled:\n                    _causal_mark(_critical_registry, "backward_begin")\n'
     '                with torch.profiler.record_function("SFT/backward"):\n                    loss.backward()\n'
     '                if profiled:\n                    _causal_mark(_critical_registry, "backward_enqueued")\n'
     '                torch.cuda.synchronize()\n'),
    ('        if profiled:\n            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))\n'
     '            (args.output / f"rank{rank}.profile.txt").write_text(prof.key_averages().table(\n'
     '                sort_by="self_cuda_time_total", row_limit=35))\n', ''),
    ('        gradient_start = time.perf_counter()\n',
     '        if profiled:\n            _causal_mark(_critical_registry, "gradient_validation_begin")\n'
     '        gradient_start = time.perf_counter()\n'),
    ('        with torch.profiler.record_function("SFT/optimizer"):\n',
     '        if profiled:\n            _causal_mark(_critical_registry, "optimizer_begin")\n'
     '        with torch.profiler.record_function("SFT/optimizer"):\n'),
    ('        phases["optimizer_seconds"] = time.perf_counter() - began\n        began = time.perf_counter()\n',
     '        phases["optimizer_seconds"] = time.perf_counter() - began\n'
     '        if profiled:\n            _causal_mark(_critical_registry, "final_sync_begin")\n'
     '        began = time.perf_counter()\n'),
    ('        rows.append(row)\n',
     '        rows.append(row)\n'
     '        if profiled:\n            _causal_finish(_critical_registry, policy)\n'
     '        profile.__exit__(None, None, None)\n'
     '        if profiled:\n'
     '            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))\n'
     '            _critical_export(_critical_registry, args.output, rank)\n'),
)


def fork_source(source):
    for before, after in SFT_PATCHES:
        profile.require(source.count(before) == 1, 'Current SFT observation seam changed')
        source = source.replace(before, after, 1)
    return source


def inverse_source(source):
    for before, after in reversed(SFT_PATCHES):
        if after:
            profile.require(source.count(after) == 1, 'Current observation inverse seam changed')
            source = source.replace(after, before, 1)
        else:
            # This anchor has already been restored by the preceding inverse.
            anchor = '        gradient_start = time.perf_counter()\n'
            profile.require(source.count(anchor) == 1, 'Original raw export inverse anchor')
            source = source.replace(anchor, before + anchor, 1)
    return source


def clock():
    before = time.perf_counter_ns()
    value = dict(perf_counter_ns=time.perf_counter_ns(), monotonic_ns=time.monotonic_ns(),
                 monotonic_raw_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW), wall_ns=time.time_ns())
    value.update(read_begin_perf_ns=before, read_end_perf_ns=time.perf_counter_ns())
    return value


def install_annotations(policy, torch, arithmetic, repetition, rank):
    registry = profile.install_annotations(policy, torch, arithmetic, repetition, rank)
    parameters = [(name, p) for name, p in policy.named_parameters() if p.requires_grad]
    profile.require(len(parameters) == 100 and all('lora_' in name for name, _ in parameters),
                    'Current full100 q/v adapter producer inventory required')
    causal = dict(rank=rank, repetition=repetition, torch=torch, parameters=[], producers=[], marks=[],
                  handles=[], events=[], finished=False, hooks_removed=False, origin=None,
                  DDP_logging_before=policy._get_ddp_logging_data(),
                  boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    registry['causal'] = causal
    for index, (name, parameter) in enumerate(parameters):
        causal['parameters'].append(dict(index=index, name=name, shape=list(parameter.shape),
            dtype=str(parameter.dtype), numel=parameter.numel(), element_size=parameter.element_size()))

        def ready(gradient, index=index, name=name):
            profile.require(causal['origin'] is not None and len(causal['producers']) < 100,
                            'One local producer callback per original adapter')
            event = torch.cuda.Event(enable_timing=True)
            label = f'E2B/causal/rank{rank}/update1/gradient_ready/{index}/{name}'
            with torch.profiler.record_function(label):
                before = clock()
                event.record(torch.cuda.current_stream())
                after = clock()
            causal['events'].append(event)
            causal['producers'].append(dict(parameter_index=index, parameter_name=name, label=label,
                before=before, after=after, shape=list(gradient.shape), dtype=str(gradient.dtype),
                numel=gradient.numel(), element_size=gradient.element_size(),
                meaning='Local tensor-gradient hook arrival; event follows the producer stream. Native DDP bucket readiness requires independent native trace joins.'))
            return gradient

        causal['handles'].append(parameter.register_hook(ready))
    return registry


def mark(registry, stage, calibrate=False):
    causal = registry['causal']; torch = causal['torch']
    label = f'E2B/causal/rank{causal["rank"]}/update1/clock/{stage}'
    with torch.profiler.record_function(label):
        before = clock()
        if calibrate:
            profile.require(causal['origin'] is None and stage == 'profile_begin', 'One pre-forward calibration')
            origin = torch.cuda.Event(enable_timing=True)
            origin.record(torch.cuda.current_stream())
            # Outside forward/backward/check/Adam phases and before any update GPU
            # work: one bracket anchors device elapsed times without in-phase sync.
            origin.synchronize()
            causal['origin'] = origin
        after = clock()
    causal['marks'].append(dict(stage=stage, label=label, before=before, after=after,
                               pre_forward_calibration=calibrate))


def finish(registry, policy):
    causal = registry['causal']
    profile.require(not causal['finished'] and len(causal['producers']) == 100
                    and {r['parameter_index'] for r in causal['producers']} == set(range(100)),
                    'Every original adapter must have one observed local producer')
    # Original final-sync has completed all current-stream producer events.
    for row, event in zip(causal['producers'], causal['events']):
        profile.require(event.query(), 'Original final synchronization did not finish a producer event')
        row['elapsed_ms_from_calibrated_origin'] = causal['origin'].elapsed_time(event)
    causal['final_clock'] = clock()
    causal['DDP_logging_after'] = policy._get_ddp_logging_data()
    causal['finished'] = True


def restore_annotations(registry):
    if registry is not None and 'causal' in registry:
        causal = registry['causal']
        if not causal['hooks_removed']:
            for handle in causal['handles']:
                handle.remove()
            causal['hooks_removed'] = True
        causal['handles'].clear()
        if not causal['finished']:
            causal['events'].clear(); causal['origin'] = None
    profile.restore_annotations(registry)


def export_annotations(registry, output, rank):
    restore_annotations(registry)
    profile.export_annotations(registry, output, rank)
    causal = registry['causal']
    payload = {k: v for k, v in causal.items() if k not in ('torch', 'origin', 'events', 'handles')}
    payload.update(schema='e2b_current_avcache_causal_observer_v1', pid=os.getpid(),
        native_DDP_reduction_unchanged=True, communication_hooks_installed=0,
        tensor_values_captured=0, retained_gradient_tensor_references=0,
        producer_hooks_return_same_gradient_object=True, synchronizations_inside_original_phases_added=0,
        calibration_scope='One CUDA event record/synchronize before forward; host bracket bounds origin GPU time. Kineto clock labels separately verify host/trace offset and drift.',
        collective_policy='Native ProcessGroup profiler sequence/type/nelems/dtype fields plus DDP bucket inventory; missing native metadata remains unknown.',
        bytes_are_logical_collective_payload_not_PCIe_wire=True, controlled_speed_claim=False,
        automatic_promotion=False)
    encoded = json.dumps(payload, separators=(',', ':'), allow_nan=False) + '\n'
    profile.require(causal['finished'] and causal['hooks_removed'] and len(encoded.encode()) <= 2**20,
                    'Completed/restored causal companion within1MiB required')
    with (output / f'rank{rank}.causal-observer.json').open('x') as stream:
        stream.write(encoded)
    causal['events'].clear(); causal['origin'] = None


MAIN_PATCHES = (
    ('        wrapper.main();completed=True\n',
     '        with AVCache(plan, args, rank):\n            wrapper.main()\n        completed=True\n'),
    ('            module.__dict__.update(_critical_install=install,_critical_export=export_annotations)\n',
     '            module.__dict__.update(_critical_install=install,_critical_export=export_annotations,\n'
     '                _causal_mark=mark,_causal_finish=finish)\n'),
)


def main_source():
    original = inspect.getsource(profile.main)
    changed = original
    for before, after in MAIN_PATCHES:
        profile.require(changed.count(before) == 1, 'Current facade source seam changed')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(MAIN_PATCHES):
        profile.require(inverse.count(after) == 1, 'Current facade inverse source seam changed')
        inverse = inverse.replace(after, before, 1)
    profile.require(inverse == original, 'Original facade source must restore byte exactly')
    return changed


def prepared():
    profile.require(profile.sha(profile.__file__) == selected.PROFILE_SHA
                    and profile.sha(selected.cache.__file__) == selected.CACHE_SHA,
                    'Frozen original raw-profile/cache facade changed')
    namespace = {**vars(profile), '__file__': str(Path(__file__).resolve()),
        'PREP': PREP, 'ADMITTED': ADMITTED, 'PROFILE_RANKS': PROFILE_RANKS,
        'AVCache': selected.AVCache, 'fork_source': fork_source,
        'install_annotations': install_annotations, 'restore_annotations': restore_annotations,
        'export_annotations': export_annotations, 'mark': mark, 'finish': finish}
    exec(compile(main_source(), __file__ + ':current-causal-facade', 'exec'), namespace)
    return namespace['main']


if __name__ == '__main__':
    prepared()()
