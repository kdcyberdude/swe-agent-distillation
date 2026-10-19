"""Original native control or provisional ordered-local projector-cache recipe."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import small_sft_common_point_run as parent
import small_sft_flash_ticket_production as provider


def rewrite(source, cached):
    source = parent.rewrite(source)
    before = "'../small_sft_common_point_binding.py'"
    after = "'../small_sft_projection_cache.py'" if cached else "'../small_sft_compressed_mlp_scratch_cache.py'"
    assert source.count(before) == 1
    changed = source.replace(before, after)
    loader = '        module = original(HERE / providers[path.name], name) if path.name in providers else original(path, name)'
    payload = loader+"\n        if path.name == 'sft.py':\n            module = _shadow.configure_sft(module)"
    marker = repr(payload)
    replacement = repr(payload+"\n        if path.name == 'small_sft_flash_attention.py' and _shadow.enabled():\n            module.create = _shadow.create")
    assert changed.count(marker) == 1
    changed = changed.replace(marker, replacement)
    assert changed.replace(replacement, marker).replace(after, before) == source
    return changed


if __name__ == '__main__':
    ordered = '--ordered-local' in sys.argv
    cached = '--projection-cache' in sys.argv
    if ordered:
        sys.argv.remove('--ordered-local')
    if cached:
        sys.argv.remove('--projection-cache')
    option = sys.argv.index('--ticket-build')
    provider.configure(Path(sys.argv[option+1]), ordered)
    del sys.argv[option:option+2]
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension,
        _residual_scope=lambda *args:nullcontext(dict(enabled=False, restored=True)), _shadow=provider)
    try:
        exec(compile(rewrite(path.read_text(), cached), __file__+':provisional-production', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        (output/f'rank{rank}.residual-rms.json').write_text(json.dumps(namespace.get('_residual_state'), indent=2)+'\n')
        provider.finish(output, rank, sys.exc_info()[0] is not None)
