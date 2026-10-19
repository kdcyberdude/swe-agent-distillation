"""Current unbind/sparse-score recipe with fixed R16384 peer rows."""
from pathlib import Path
import small_sft_unbind_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    edits = [("'../small_sft_zero_reconstruction_binding.py'", "'../small_sft_unbind_16k.py'"),
             ('Original head4/head1 R12288 BF16/F32 recipe', 'Original head4/head1 R16384 BF16/F32 recipe')]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact current unbind worker required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('New-cache R16384 source inverse failed')
    return changed


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path))
    try:
        exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'), namespace)
    finally:
        import json, os, sys
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.unbind-inputs.json").write_text(
            json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
