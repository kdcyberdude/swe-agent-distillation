"""Retain the sparse audit arithmetic; encode NumPy boolean output scalars."""
import importlib.util
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sparse_reference_serialization_v1',
    HERE/'baseline32k-large-attention-sparse-reference-v1.py')
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
source = inspect.getsource(old.run)
before = "json.dumps(result,indent=2,allow_nan=False)"
after = "json.dumps(result,indent=2,allow_nan=False,default=lambda value: value.item())"
if source.count(before) != 1 or after in source:
    raise ValueError('Only one output scalar serialization seam')
changed = source.replace(before,after,1)
if changed.replace(after,before,1) != source:
    raise ValueError('Unchanged sparse numerical arithmetic and decision')
scope = dict(old.run.__globals__,__file__=__file__)
exec(compile(changed,__file__+':serialization','exec'),scope)
run = scope['run']

if __name__ == '__main__':
    parser = old.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path); args = parser.parse_args()
    if args.output is None: print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
    else: run(args.output)
