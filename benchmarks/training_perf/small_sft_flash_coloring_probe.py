"""Retained local1 FP32 gates, native brackets, and ordered-backward repeatability."""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import statistics

import small_sft_local_gqa_probe as layout
import small_sft_flash_attention as native
import small_sft_flash_coloring as candidate


HERE = Path(__file__).parent
REFERENCE = HERE/'research/sft_mfu_20261013/attention_probe.py'


def source():
    parent = layout.load(REFERENCE, 'colored_local_reference_source')
    changed = layout.rewrite(inspect.getsource(parent.run))
    edits = [
        ("'direct_native_gqa'", "'colored'"),
        ("'current_vs_GQA'", "'current_vs_colored'"),
        ("'GQA_repeat'", "'colored_repeat'"),
        ('Current8repeatedKVheads vs direct1sharedKVhead; actualstoredinputstrides restored. Native perheadBF16gradients/sum retained by pinnedTorch implementation. Operationonly, no model/MFU/qualityclaim.',
         'Native8repeatedKVheads and fixed18phase native backward; original forward/HF BF16 reductions. Operation only, no model/MFU/quality claim.'),
        ('    timing={}', "    timing={}; event_timing={}\n    family_pass['current_flash_after']=family_pass['current_flash']"),
        ("{'native':native,**functions}.items()", "{'native':native,**functions,'current_flash_after':window}.items()"),
        ('            times=[]', '            times=[]; event_times=[]'),
        ('''                torch.cuda.synchronize();start=time.monotonic()
                result=execute(fn)
                torch.cuda.synchronize();times.append(time.monotonic()-start);del result''',
         '''                torch.cuda.synchronize();start=time.monotonic()
                first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
                first.record();result=execute(fn);last.record();last.synchronize()
                times.append(time.monotonic()-start);event_times.append(first.elapsed_time(last)/1000);del result'''),
        ('            timing[name]=times', '            timing[name]=times;event_timing[name]=event_times'),
        ("'timings_seconds':timing,", "'timings_seconds':timing,'timing_event_seconds':event_timing,"),
    ]
    for before, after in edits:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after, 1)
    compile(changed, __file__+':original-reference', 'exec')
    return changed


def raw_checks(torch, parent, capture, extension, report, persist):
    from safetensors.torch import load_file
    spec = importlib.util.spec_from_file_location('small_sft_flash_coloring_ext', extension)
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    tensors = load_file(str(capture/'operands.safetensors'), device='cuda')
    q, k, v, g = (tensors[name] for name in ('query', 'key', 'value', 'upstream_gradient'))
    def operands(length):
        query = q[:, :, :length].transpose(1, 2)
        key, value = [t[:, :, :length].expand(-1, 8, -1, -1).transpose(1, 2).contiguous() for t in (k, v)]
        incoming = g[:, :length]
        output, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
            query, key, value, None, None, length, length, 0., True, False,
            scale=1., window_size_left=511, window_size_right=0)
        return incoming, query, key, value, output, lse, seed, offset
    def native_backward(args):
        incoming, query, key, value, output, lse, seed, offset = args
        length = query.shape[1]
        return torch.ops.aten._flash_attention_backward(incoming, query, key, value, output, lse,
            None, None, length, length, 0., True, seed, offset,
            scale=1., window_size_left=511, window_size_right=0)
    def identical(a, b):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    args = operands(q.shape[2])
    control = native_backward(args)
    actual = library.backward(*args[:6])
    repeated = library.backward(*args[:6])
    raw = dict(native_bytes={name:identical(a, b) for name, a, b in zip(('dQ', 'dK', 'dV'), actual, control)},
               repeated_bytes={name:identical(a, b) for name, a, b in zip(('dQ', 'dK', 'dV'), actual, repeated)})
    report['raw_per_head_checks'] = raw
    persist()
    assert raw['native_bytes']['dK'] and raw['native_bytes']['dV']
    assert all(raw['repeated_bytes'].values())
    del control, actual, repeated, args
    report['prefix_FP64_checks'] = []
    for length in (1, 33, 65, 513, 1025):
        args = operands(length)
        actual = library.backward(*args[:6])
        reference = parent.tiled_reference(torch, q[:, :, :length], k[:, :, :length],
                                           v[:, :, :length], g[:, :length], dtype=torch.float64)
        values = dict(Y=args[4], dQ=actual[0].transpose(1, 2),
                      dK=actual[1].sum(2).unsqueeze(1), dV=actual[2].sum(2).unsqueeze(1))
        metrics = {name:parent.metrics(torch, values[name].cpu(), reference[name].cpu(), name)
                   for name in values}
        row = dict(tokens=length, metrics=metrics, passed=all(v['passed'] for v in metrics.values()))
        report['prefix_FP64_checks'].append(row)
        persist()
        assert row['passed'], (length, metrics)
        del actual, reference, values, args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    changed = source()
    if args.inspect:
        assert "reference={name:t.cpu() for name,t in tiled_reference(torch,q,k,v,g).items()}" in changed
        assert "'timing_event_seconds':event_timing" in changed and 'current_flash_after' in changed
        assert "family_pass[family]=native_pass and all(m['passed']" in changed
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'result.json').write_text(json.dumps(dict(passed=True,
            scope='CPU source composition only: unchanged retained FP32 reference/policy, '
                  'native forward and HF reductions; native-before/colored/native-after '
                  'seven wall/event timing samples. No GPU arithmetic or cost evidence.'), indent=2)+'\n')
        return
    assert args.capture is not None and args.build is not None
    build = json.loads((args.build/'result.json').read_text())
    extension = Path(build['library'])
    parent = layout.load(REFERENCE, 'colored_local_reference')
    assert build['passed'] and parent.sha(extension) == build['library_sha256']
    metadata, header, pins = layout.inspect_actual(parent, args.capture)
    scope = {**vars(parent), '_current_flash':native.create,
        '_direct_gqa':lambda torch, **kwargs:candidate.create(torch, extension=extension, **kwargs),
        'FIXTURE':args.capture, 'PINS':pins, 'inspect_fixture':lambda:(metadata, header)}
    exec(compile(changed, __file__+':original-reference', 'exec'), scope)
    scope['run'](args.output)
    path = args.output/'result.json'
    report = json.loads(path.read_text())
    def persist():
        path.write_text(json.dumps(report, indent=2)+'\n')
    report.update(extension_sha256=build['library_sha256'], complete=False)
    persist()
    assert all(report['per_family_pass'].values())
    assert all(report['byte_checks']['colored_repeat'].values())
    assert all(report['byte_checks']['current_vs_colored'][name] for name in ('Y', 'dK', 'dV'))
    import torch
    assert not torch.are_deterministic_algorithms_enabled()
    raw_checks(torch, parent, args.capture, extension, report, persist)
    report['costs'] = {}
    for label, key in (('wall', 'timings_seconds'), ('event', 'timing_event_seconds')):
        values = report[key]
        means = {name:statistics.mean(values[name]) for name in ('current_flash', 'colored', 'current_flash_after')}
        medians = {name:statistics.median(values[name]) for name in means}
        overhead = means['colored']-min(means['current_flash'], means['current_flash_after'])
        report['costs'][label] = dict(means=means, medians=medians,
            added_seconds_per_28_local_backwards=28*overhead,
            conditional_prior_projector_saving_after_overhead=.08238195300093931-28*overhead)
    stats = torch.cuda.memory_stats()
    report.update(complete=True, allocator_retries=stats['num_alloc_retries'], OOMs=stats['num_ooms'],
        qualification='Retained full32K represented-input FP32 gates plus FP64 actual-operand prefixes, '
                      'raw native per-head dK/dV identity and all-gradient repeatability. '
                      'Conditional prior projector saving is a screening estimate across cohorts; '
                      'no additive whole-model speed, quality or >70 claim.')
    persist()
    assert report['allocator_retries'] == report['OOMs'] == 0


if __name__ == '__main__':
    main()
