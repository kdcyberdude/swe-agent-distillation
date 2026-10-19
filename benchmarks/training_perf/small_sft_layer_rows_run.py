"""Selective own-first recipe with the bounded per-layer R8192/R16384 partition."""
from pathlib import Path
import small_sft_selective_schedule_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    before = "'../small_sft_selective_schedule.py'"
    after = "'../small_sft_layer_rows.py'"
    if source.count(before) != 1:
        raise ValueError('Exact qualified selective schedule worker required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Per-layer partition source inverse failed')
    return changed


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path))
    try:
        exec(compile(rewrite(path.read_text()), __file__+':recipe', 'exec'), namespace)
    finally:
        import json, os, sys
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.unbind-inputs.json").write_text(
            json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
