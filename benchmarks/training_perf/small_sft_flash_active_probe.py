"""Original accuracy gates plus zero-tile byte identity, flags and bounded costs."""
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time


HERE = Path(__file__).parent
ordered_build = None
if '--ordered-build' in sys.argv:
    index = sys.argv.index('--ordered-build')
    ordered_build = Path(sys.argv[index+1])
    del sys.argv[index:index+2]


def library(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


bootstrap_source = (HERE/'small_sft_flash_ticket_probe.py').read_text()
assert bootstrap_source.count('small_sft_flash_ticket_ext') == 2
changed = bootstrap_source.replace('small_sft_flash_ticket_ext', 'small_sft_flash_active_ext')
assert changed.replace('small_sft_flash_active_ext', 'small_sft_flash_ticket_ext') == bootstrap_source
bootstrap = dict(__name__='active_probe_bootstrap', __file__=__file__)
exec(compile(changed, __file__+':same-original-gates', 'exec'), bootstrap)
original = bootstrap['original']
pinned_raw = original.raw_checks


def timed(torch, function):
    for _ in range(2):
        result = function()
        del result
    wall, events = [], []
    for _ in range(7):
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.monotonic()
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        wall.append(time.monotonic()-start)
        events.append(begin.elapsed_time(end)/1000)
        del result
    return dict(wall=wall, event=events, mean_wall=statistics.mean(wall), mean_event=statistics.mean(events))


def zero_checks(torch, parent, capture, extension, report, persist):
    from safetensors.torch import load_file
    assert ordered_build is not None
    receipt = json.loads((ordered_build/'result.json').read_text())
    assert receipt['passed'] and parent.sha(Path(receipt['library'])) == receipt['library_sha256']
    ordered = library(receipt['library'], 'small_sft_flash_ticket_ext')
    active = library(extension, 'small_sft_flash_active_ext')
    tensors = load_file(str(capture/'operands.safetensors'), device='cuda')
    q, k, v, stored = (tensors[key] for key in ('query', 'key', 'value', 'upstream_gradient'))
    length = q.shape[2]
    query = q.transpose(1, 2)
    key, value = [x.expand(-1, 8, -1, -1).transpose(1, 2).contiguous() for x in (k, v)]
    output, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
        query, key, value, None, None, length, length, 0., True, False,
        scale=1., window_size_left=511, window_size_right=0)
    rows = (length+63)//64
    reference_statuses, references = [], {}
    report['zero_tile_cases'] = []
    def identical(a, b):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    for layout in ('BSHD', 'head_major_backing'):
        for pattern, tail in (('zero', 0), ('negative_zero', 0), ('last47', 47), ('last1396', 1396)):
            incoming = torch.full_like(stored, -0. if pattern == 'negative_zero' else 0.)
            if tail:
                incoming[:, -tail:].copy_(stored[:, -tail:])
            if layout == 'head_major_backing':
                incoming = incoming.transpose(1, 2).contiguous().transpose(1, 2)
            data = (incoming, query, key, value, output, lse)
            full = ordered.backward(*data)
            reference_statuses.append(full[3])
            actual = active.backward(*data)
            bootstrap['STATUSES'].append(actual[3])
            repeated = active.backward(*data)
            bootstrap['STATUSES'].append(repeated[3])
            expected = (incoming.contiguous().view(torch.int16) & 0x7fff).ne(0).any(-1)[0].transpose(0, 1)
            expected = torch.nn.functional.pad(expected, (0, rows*64-length), value=False).view(8, rows, 64).any(-1).to(torch.int32)
            flags = actual[3][2:].view(8, rows)
            flags_match = torch.equal(flags, expected)
            same = {name:identical(a,b) for name,a,b in zip(('dQ','dK','dV'),actual,full)}
            repeat = {name:identical(a,b) for name,a,b in zip(('dQ','dK','dV'),actual,repeated)}
            finite = all(bool(torch.isfinite(x).all()) for x in actual[:3])
            row = dict(layout=layout, pattern=pattern, incoming_strides=list(incoming.stride()),
                active_tiles=int(flags.sum()), total_tiles=flags.numel(), flags_match=flags_match,
                full_ordered_bytes=same, repeated_bytes=repeat, finite=finite)
            report['zero_tile_cases'].append(row)
            persist()
            assert flags_match and all(same.values()) and all(repeat.values()) and finite
            if not tail:
                assert all(int(torch.count_nonzero(x)) == 0 for x in actual[:3]) and row['active_tiles'] == 0
            else:
                if tail not in references:
                    higher = parent.tiled_reference(torch, q, k, v, incoming, dtype=torch.float32)
                    references[tail] = {name:x.cpu() for name,x in higher.items()}
                    del higher
                values = dict(Y=output, dQ=actual[0].transpose(1, 2),
                    dK=actual[1].sum(2).unsqueeze(1), dV=actual[2].sum(2).unsqueeze(1))
                metrics = {name:parent.metrics(torch, x.cpu(), references[tail][name], name) for name,x in values.items()}
                row['FP32_metrics'] = metrics
                persist()
                assert all(x['passed'] for x in metrics.values())
                del values
            del full, actual, repeated
            def native():
                return torch.ops.aten._flash_attention_backward(incoming, query, key, value, output, lse,
                    None, None, length, length, 0., True, seed, offset,
                    scale=1., window_size_left=511, window_size_right=0)
            def full_ordered():
                result = ordered.backward(*data)
                reference_statuses.append(result[3])
                return result[:3]
            def selective():
                return bootstrap['checked'](active, *data)
            row['timings'] = {name:timed(torch, fn) for name,fn in
                (('native_before',native), ('full_ordered',full_ordered), ('selective_ordered',selective), ('native_after',native))}
            persist()
    statuses = [x.cpu().tolist() for x in reference_statuses]
    assert all(x[1] == 0 for x in statuses)
    report.update(full_ordered_reference_statuses_passed=True, zero_tile_case_count=len(report['zero_tile_cases']),
        active_flag_scope='Only ordering waits/publication omitted for actual zero incoming tiles; every native arithmetic product and atomicAdd retained. No whole-model numerical or MFU qualification.')
    persist()


def raw_checks(*args):
    pinned_raw(*args)
    zero_checks(*args)


original.raw_checks = raw_checks
if __name__ == '__main__':
    bootstrap['main']()
