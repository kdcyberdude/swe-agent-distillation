"""Original full-input FP32 attention gates with restored actual tensor strides."""
import importlib.util
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rewrite(source):
    edits = [
        ('for tile in ((2 if torch.cuda.get_device_capability()[0]==8 else 4),):',
         'for tile in (0, 1):'),
        ("q, k, v, incoming = (cpu[name].to('cuda') for name in ('query', 'key', 'value', 'incoming'))",
         """def restore(name):
        info = metadata[name]
        tensor = torch.empty_strided(info['shape'], info['stride'], device='cuda', dtype=cpu[name].dtype)
        tensor.copy_(cpu[name])
        return tensor
    q, k, v, incoming = (restore(name) for name in ('query', 'key', 'value', 'incoming'))"""),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact original full-input attention probe required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Attention probe source inverse failed')
    return changed


def main():
    path = HERE / 'research/small_sft_util50_workspace_probe.py'
    spec = importlib.util.spec_from_file_location('sparse_score_probe_parent', path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    original = parent.load

    def selected(path, name):
        if path.name == 'small_sft_util50_score_workspace.py':
            path = HERE / 'small_sft_sparse_score.py'
        return original(path, name)

    scope = {**vars(parent), 'load': selected, '__doc__': __doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)), __file__ + ':probe', 'exec'), scope)
    scope['main']()


if __name__ == '__main__':
    main()
