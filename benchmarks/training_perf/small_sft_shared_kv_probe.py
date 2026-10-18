"""Full retained-input FP32 gates and timings for shared K/V gradient reduction."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    path = HERE / 'research/small_sft_util50_workspace_probe.py'
    spec = importlib.util.spec_from_file_location('shared_kv_probe_parent', path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    original_load = parent.load

    def selected(path, name):
        if path.name == 'small_sft_util50_score_workspace.py':
            return original_load(HERE / 'small_sft_shared_kv_attention.py', name)
        return original_load(path, name)

    source = inspect.getsource(parent.main)
    before = 'for tile in ((2 if torch.cuda.get_device_capability()[0]==8 else 4),):'
    if source.count(before) != 1:
        raise ValueError('Exact retained-input numerical probe required')
    scope = {**vars(parent), 'load': selected, '__doc__': __doc__}
    exec(compile(source.replace(before, 'for tile in (0, 1, 2, 3):', 1), __file__ + ':probe', 'exec'), scope)
    scope['main']()
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    (output / 'configurations.json').write_text(json.dumps(dict(
        configs={0: 'current per-head BF16 cast/reduction', 1: 2048, 2: 3072, 3: 4096},
        scope='Candidates use all8heads, shared FP32 K/V accumulation and one final BF16 cast. BF16/F32 primal/packing/dQ unchanged. Reduced gradients require numerical and training-quality gates. No MFU claim.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
