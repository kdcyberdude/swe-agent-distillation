"""Same retained-input FP32 attention gates for four bounded prefix schedules."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    path = HERE / 'research/small_sft_util50_workspace_probe.py'
    spec = importlib.util.spec_from_file_location('schedule_probe_parent', path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    original_load = parent.load

    def selected(path, name):
        if path.name == 'small_sft_util50_score_workspace.py':
            return original_load(HERE / 'small_sft_attention_schedule.py', name)
        return original_load(path, name)

    source = inspect.getsource(parent.main)
    before = 'for tile in ((2 if torch.cuda.get_device_capability()[0]==8 else 4),):'
    if source.count(before) != 1:
        raise ValueError('Exact original full-input numerical probe required')
    changed = source.replace(before, 'for tile in (0, 1, 2, 3):', 1)
    scope = {**vars(parent), 'load': selected, '__doc__': __doc__}
    exec(compile(changed, __file__ + ':probe', 'exec'), scope)
    scope['main']()
    import small_sft_attention_schedule as schedule
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    (output / 'configurations.json').write_text(json.dumps(dict(
        configs=schedule.CONFIGS, columns=['query_rows', 'SM89_heads', 'SM120_heads'],
        scope='0 reproduces current head/query schedule; same BF16/F32 packing and bounded storage. Full32K FP32 operation gates only; no model timing or sustained MFU claim.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
