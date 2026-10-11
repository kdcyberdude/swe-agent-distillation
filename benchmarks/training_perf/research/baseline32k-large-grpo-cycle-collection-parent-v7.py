"""Fresh actual six-card parent after the unconsumed capacity CLI failure."""
import argparse
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
prior = __import__('baseline32k-large-grpo-cycle-collection-parent-v6')
before = 'baseline32k-large-grpo-cycle-task8-supervisor_v2-v5'
after = 'baseline32k-large-grpo-cycle-task8-supervisor_v2-v6'
original = prior.run.__code__
if original.co_consts.count(before) != 1:
    raise ValueError('Only original collector module route changes')
code = original.replace(co_consts=tuple(after if value == before else value for value in original.co_consts))
if code.replace(co_consts=original.co_consts) != original:
    raise ValueError('Original actual parent body inverse changed')
namespace = dict(prior.run.__globals__,
    PREP=HERE/'baseline32k-large-grpo-cycle-collection-PREP-v7.json',
    AP=HERE/'baseline32k-large-grpo-cycle-collection-admitted-v7.json')
run = FunctionType(code, namespace, prior.run.__name__, prior.run.__defaults__, prior.run.__closure__)
run.__kwdefaults__ = prior.run.__kwdefaults__


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true'); parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path); args = parser.parse_args()
    if args.run: run(args.output,args.plan.resolve())
    else: print('{"default_off":true,"GPU_Docker_counter_processes":0,"complete_cycle_qualified":false}')
