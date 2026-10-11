"""Original TRAIN8 pending3–5 collector with the earned epoch0 prefix retained."""
import argparse
import json
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
general = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v2')
handoff = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v4')
names, prescribed_gate = general.names, general.prescribed_gate

routes = {'-preparation-v5.json': '-preparation-v6.json',
          '-admitted-plan-v4.json': '-admitted-plan-v3.json',
          '-admitted-plan-v5.json': '-admitted-plan-v6.json'}
original = handoff.prepared.__code__
if any(original.co_consts.count(before) != 1 for before in routes):
    raise ValueError('Only three explicit original continuation metadata routes')
code = original.replace(co_consts=tuple(routes.get(value, value) if isinstance(value, str)
                                        else value for value in original.co_consts))
if code.replace(co_consts=original.co_consts) != original:
    raise ValueError('Original collector handoff inverse changed')
namespace = dict(handoff.prepared.__globals__, prior=general, __file__=str(Path(__file__).resolve()))
_prepared = FunctionType(code, namespace, handoff.prepared.__name__,
    handoff.prepared.__defaults__, handoff.prepared.__closure__)
_prepared.__kwdefaults__ = handoff.prepared.__kwdefaults__


def prepared(epoch):
    if epoch != 1:
        raise ValueError('Only original TRAIN8 epoch1 pending3–5 continuation')
    return _prepared(epoch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if args.run:
        plan = json.loads(args.plan.read_text())
        prepared(plan['epoch_index'])['execute'](args.output.resolve(), args.plan.resolve())
    else:
        print('{"default_off":true,"GPU_Docker_framework_calls":0,"earned_prefix_repeated":false}')
