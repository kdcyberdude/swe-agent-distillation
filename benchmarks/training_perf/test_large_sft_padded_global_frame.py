import inspect
import textwrap

import torch

from benchmarks.training_perf import large_sft_padded_global_frame as module
from benchmarks.training_perf import large_sft_padded_global_probe as probe


def test_actual_padded_layout_preserves_contiguous_head_rows_and_natural_FP32_pending():
    k,v=module.padded_KV(torch,129,'cpu')
    assert k.shape==v.shape==(1,4,129,512)
    assert k.stride()[1]==v.stride()[1]==32768*512 and k.stride()[2:]==(512,1)
    assert not k.is_contiguous() and all(k[:,head].is_contiguous() for head in range(4))
    pending=torch.zeros_like(k,dtype=torch.float32)
    assert pending.is_contiguous() and pending.stride()[1]==129*512
    assert bool(k.isnan().all() and v.isnan().all())


def test_constructor_and_probe_keep_original_arithmetic_cursors_and_all_fixed_gates():
    assert module.source().replace(module.AFTER,module.BEFORE,1)==textwrap.dedent(inspect.getsource(module.original.__init__))
    assert module._provider.__globals__['attention'].Frame is module.Frame
    assert probe.run.__globals__['candidate'] is module
    assert probe.run.__globals__['_full_reference'] is probe.parent.full_reference
    source=probe.source()
    for phrase in ('for head in (0,3):','capture.operation_errors','len(report[\'checks\'])==2*32*4','zero=True'):
        assert phrase in source
