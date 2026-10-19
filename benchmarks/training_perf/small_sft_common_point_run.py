"""Bounded native trajectory with same-weight candidate gradient observations."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import small_sft_residual_rms_model_run as parent
import small_sft_common_point as shadow


def rewrite(source):
    source = parent.rewrite(source)
    loader = '        module = original(HERE / providers[path.name], name) if path.name in providers else original(path, name)'
    replaced = loader+"\n        if path.name == 'sft.py':\n            module = _shadow.configure_sft(module)"
    edits = [
        ("'../small_sft_compressed_mlp_scratch_cache.py'", "'../small_sft_common_point_binding.py'"),
        ('    edits = [\n', '    edits = [\n        ('+repr(loader)+', '+repr(replaced)+'),\n'),
        ('_configure_cache=configure)', '_configure_cache=configure, _shadow=_shadow)'),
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
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension,
                     _residual_scope=lambda *args: nullcontext(dict(enabled=False, restored=True)),
                     _shadow=shadow)
    try:
        exec(compile(rewrite(path.read_text()), __file__+':common-point', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
