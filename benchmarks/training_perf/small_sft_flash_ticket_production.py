"""Provisional native-forward provider; validate ordered backward before updates."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import ModuleType

import small_sft_flash_ticket_common_point_binding as shared


_enabled = False
_pending = []
_residents = None
_stats = dict(enabled=False, calls=0, checked_backwards=0, checked_updates=0,
              all_statuses_passed=True, production_qualified=False)


def configure(build, enabled):
    global _enabled
    assert not _enabled and not _pending and _stats['calls'] == 0
    _enabled = enabled
    _stats['enabled'] = enabled
    if enabled:
        shared.configure(build)
        receipt = json.loads((Path(build)/'result.json').read_text())
        _stats['extension_sha256'] = receipt['library_sha256']


def enabled():
    return _enabled


def backward(*operands):
    assert _enabled and len(_pending) < 28
    result = shared._library.backward(*operands)
    assert len(result) == 4
    _pending.append((operands[1].shape[1], result[3]))
    _stats['calls'] += 1
    return result[:3]


def verify_update(torch):
    global _residents
    assert _enabled and len(_pending) == 28
    if _residents is None:
        _residents = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    rows, passed = shared.validate(_pending, _residents)
    _stats['all_statuses_passed'] &= passed
    assert passed, 'Ordered native backward reported failure or incomplete work'
    _stats['checked_backwards'] += len(rows)
    _stats['checked_updates'] += 1
    _pending.clear()


def attention_source():
    source = Path(__file__).with_name('small_sft_flash_attention.py').read_text()
    before = '''            gradients = torch.ops.aten._flash_attention_backward(
                incoming, query, key, value, output, lse, None, None,
                ctx.length, ctx.length, 0., True, seed, offset,
                scale=1., window_size_left=511, window_size_right=0)'''
    after = '            gradients = _ordered_backward(incoming, query, key, value, output, lse)'
    assert source.count(before) == 1
    changed = source.replace(before, after)
    assert changed.replace(after, before) == source
    return changed


def create(torch, *, mask, enabled=False):
    assert enabled and _enabled
    source = attention_source()
    _stats['native_attention_source_sha256'] = hashlib.sha256(source.encode()).hexdigest()
    module = ModuleType('fixed_native_forward_ordered_backward')
    module.__dict__.update(_ordered_backward=backward)
    exec(compile(source, __file__+':native-forward', 'exec'), module.__dict__)
    return module.create(torch, mask=mask, enabled=True)


def rewrite_sft(source):
    before = '''                with torch.profiler.record_function("SFT/backward"):
                    loss.backward()'''
    after = before+'\n                    _ticket.verify_update(torch)'
    assert source.count(before) == 1
    changed = source.replace(before, after)
    assert changed.replace(after, before) == source
    return changed


def configure_sft(module):
    if not _enabled:
        return module
    source = rewrite_sft(inspect.getsource(module.main))
    namespace = {**vars(module), '_ticket':sys.modules[__name__]}
    exec(compile(source, __file__+':verify-before-optimizer', 'exec'), namespace)
    module.main = namespace['main']
    _stats['sft_source_sha256'] = hashlib.sha256(source.encode()).hexdigest()
    return module


def finish(output, rank, failed):
    output.mkdir(parents=True, exist_ok=True)
    report = dict(_stats, residents=_residents, pending_calls=len(_pending),
        complete=not failed and not _pending and _stats['calls'] == _stats['checked_backwards'],
        scope='Production placement and timing diagnostic only. Original-native common-point '
              'comparison has local adapter outliers above .02 L2; native repeat also has an outlier. '
              'Numerical/training-quality qualification remains open; no MFU milestone claim.')
    (output/f'rank{rank}.ordered-local.json').write_text(json.dumps(report, indent=2)+'\n')
    if not failed:
        assert report['complete'] and report['all_statuses_passed']
