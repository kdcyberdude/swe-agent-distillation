"""Current compressed recipe with a uniform15360 frozen-MLP row transfer."""
import json
import os
from pathlib import Path
import sys

import small_sft_compressible_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    before = "'../small_sft_selective_schedule.py'"
    after = "'../small_sft_uniform_rows.py'"
    if source.count(before) != 1:
        raise ValueError('Exact current compressed/selective recipe required')
    changed = source.replace(before,after,1)
    if changed.replace(after,before,1) != source:
        raise ValueError('Uniform-row worker source inverse failed')
    return changed


if __name__ == '__main__':
    option = sys.argv.index('--compressible-extension')
    extension_path = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__',__file__=str(path),_compressed_extension=extension_path)
    try:
        exec(compile(rewrite(path.read_text()),__file__+':recipe','exec'),namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True,exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.unbind-inputs.json").write_text(
            json.dumps(namespace.get('_unbind_state'),indent=2)+'\n')
