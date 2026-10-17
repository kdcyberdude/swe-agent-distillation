"""Original full32K FP32 Y/dQ/dK/dV gate for one measured forward winner."""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import sys

try:
    from . import small_sft_forward_candidate as candidate
except ImportError:
    import small_sft_forward_candidate as candidate


def restore_layout(query, key, value, incoming):
    """Restore captured BHSD values to the model's physical BSHD storage."""
    return (*(t.transpose(1, 2).contiguous().transpose(1, 2) for t in (query, key, value)), incoming)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=candidate.CASES)
    args, remaining = parser.parse_known_args()
    path = Path(__file__).resolve().parent / 'research/small_sft_util50_workspace_probe.py'
    spec = importlib.util.spec_from_file_location('forward_qualification_parent', path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    original_load = parent.load

    def load(path, name):
        if path.name == 'small_sft_util50_score_workspace.py':
            return SimpleNamespace(create=lambda torch, *, enabled, tile:
                                   candidate.create(torch, enabled=enabled, case=args.case))
        return original_load(path, name)

    source = inspect.getsource(parent.main)
    before = "q, k, v, incoming = (cpu[name].to('cuda') for name in ('query', 'key', 'value', 'incoming'))"
    after = before + '\n    q, k, v, incoming = _restore_layout(q, k, v, incoming)'
    if source.count(before) != 1:
        raise ValueError('Exact retained-input qualification probe required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Qualification layout source inverse failed')
    scope = {**vars(parent), 'load': load, '_restore_layout': restore_layout}
    exec(compile(changed, __file__ + ':probe', 'exec'), scope)
    previous = sys.argv
    try:
        sys.argv = [previous[0], *remaining]
        scope['main']()
        output = Path(remaining[remaining.index('--output') + 1])
        (output / 'configuration.json').write_text(json.dumps(dict(
            case=args.case, layout='Captured BHSD values restored to model physical BSHD storage before both native/candidate/oracle; incoming unchanged.', scope='Selected current head4/head1 backward unchanged. One forward winner only; full32K original FP32 Y/dQ/dK/dV gates. Timing screen and model/quality/sustained qualification remain separate.'), indent=2) + '\n')
    finally:
        sys.argv = previous


if __name__ == '__main__':
    main()
