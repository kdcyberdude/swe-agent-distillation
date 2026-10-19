"""Bounded actual-forward INT8 cache on the unchanged norm/RoPE/PLE recipe."""
from functools import partial
import json
import os
from pathlib import Path
import sys


if __name__ == '__main__':
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    import small_sft_norm_rope as norm_rope
    from small_sft_frozen_embeddings import binding as embeddings

    verify = '--verify-cache' in sys.argv
    if verify:
        sys.argv.remove('--verify-cache')
    resident = '--resident-cache' in sys.argv
    if resident:
        sys.argv.remove('--resident-cache')
    output = Path(sys.argv[sys.argv.index('--output') + 1])

    def configure(module):
        module.binding = partial(module.binding, verify=verify, output=output, resident=resident)
        return module

    path = Path(__file__).parent / 'research/small_sft_util50_bank12_run.py'
    source = path.read_text()
    edits = [
        ("'small_sft_util50_score_workspace.py'", "'small_sft_util50_head_selected.py'"),
        ("'small_sft_util50_bank12_binding.py'", "'../small_sft_forward_cache.py'"),
        ("        if path.name == 'small_sft_score_attention.py':",
         "        if path.name == 'small_sft_mlp_replay.py':\n            module = _configure_cache(module)\n        if path.name == 'small_sft_score_attention.py':"),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact selected BF16/head/peer recipe required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Actual-forward runner source inverse failed')
    capacity = None
    try:
        with embeddings(torch, gemma, enabled=True) as capacity, norm_rope.binding(torch, gemma, enabled=True):
            exec(compile(changed, __file__ + ':recipe', 'exec'),
                 dict(__name__='__main__', __file__=str(path), _configure_cache=configure))
    finally:
        output.mkdir(parents=True, exist_ok=True)
        (output / f"rank{os.environ.get('LOCAL_RANK', '0')}.int8-recipe.json").write_text(json.dumps(dict(
            diagnostic=verify, resident=resident, PLE_capacity=capacity,
            allocator_after_restore={key: torch.cuda.memory_stats().get(key) for key in
                                     ('num_alloc_retries', 'num_ooms', 'allocated_bytes.all.current',
                                      'allocated_bytes.all.peak', 'reserved_bytes.all.peak')}
                                    if torch.cuda.is_initialized() else None,
            scope='Original head4/head1 R12288 BF16/F32 recipe plus Q/K norm/RoPE fusion and bounded actual-forward INT8 context. Cache binding exits before PLE table restoration.'),
            indent=2, allow_nan=False) + '\n')
        report = output / 'result.json'
        if os.environ.get('LOCAL_RANK', '0') == '0' and report.exists():
            result = json.loads(report.read_text())
            result['diagnostic_timing'] = bool(result.get('diagnostic_timing') or verify)
            result['actual_forward_cache'] = dict(verification=verify, resident=resident)
            if verify:
                result['measurement_scope'] += '; includes actual-cache FP32 verification overhead; diagnostic timing'
            report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
