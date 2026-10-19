"""Native current-recipe worker with warm-only support observation and state hashes."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import small_sft_residual_rms_model_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    edits = [
        ('    import small_sft_residual_rms_capture as state_hashes\n',
         '    import small_sft_residual_rms_capture as state_hashes\n    import small_sft_late_support as support\n'),
        ('state_hashes.binding(torch, gemma, output=output, rank=int(os.environ.get(\'LOCAL_RANK\',\'0\')), observe=False),',
         'state_hashes.binding(torch, gemma, output=output, rank=int(os.environ.get(\'LOCAL_RANK\',\'0\')), observe=False), support.binding(torch, gemma, output=output, rank=_support_rank, example=_support_example),'),
    ]
    changed = source
    for before, after in edits:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    assert inverse == source
    return changed


if __name__ == '__main__':
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    fixture = Path(__file__).parent/'research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json'
    examples = json.loads(fixture.read_text())['examples']
    assert len(examples) == 6
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension,
                     _residual_scope=lambda *args: nullcontext(dict(enabled=False, restored=True)),
                     _support_rank=rank, _support_example=examples[rank])
    try:
        exec(compile(rewrite(path.read_text()), __file__+':support', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        if rank == 0 and (output/'result.json').exists():
            report = json.loads((output/'result.json').read_text())
            report['diagnostic_timing'] = True
            report['measurement_scope'] += '; native warm-backward support diagnostic, no performance qualification'
            (output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
