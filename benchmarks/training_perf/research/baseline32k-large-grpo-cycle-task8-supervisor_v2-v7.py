"""Original epoch2 only-seed5 collector and original capacity child command dispatch."""
from pathlib import Path
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v6')
general, HERE = prior.general, prior.HERE
names, prescribed_gate = general.names, general.prescribed_gate
routes = {'-preparation-v7.json': '-preparation-v8.json',
          '-admitted-plan-v7.json': '-admitted-plan-v8.json'}
original = prior._prepared.__code__
if any(original.co_consts.count(before) != 1 for before in routes):
    raise ValueError('Only two append-only original phase metadata routes')
code = original.replace(co_consts=tuple(routes.get(value,value) if isinstance(value,str)
                                       else value for value in original.co_consts))
if code.replace(co_consts=original.co_consts) != original:
    raise ValueError('Original typed collector handoff inverse changed')
namespace = dict(prior._prepared.__globals__, __file__=str(Path(__file__).resolve()))
_prepared = FunctionType(code, namespace, prior._prepared.__name__,
    prior._prepared.__defaults__, prior._prepared.__closure__)
_prepared.__kwdefaults__ = prior._prepared.__kwdefaults__


def prepared(epoch):
    if epoch != 2:
        raise ValueError('Only original TRAIN8 epoch2 prescribed seed5 continuation')
    return _prepared(epoch)


def command_prepared(epoch):
    if epoch == 0:
        # The unchanged original CLI selects0 for capacity regardless of phase.
        # Only its original service request is exposed; epoch0 cannot execute.
        return dict(service=general.prepared(0)['service'])
    return prepared(epoch)


def main():
    body = general.prior.main
    function = FunctionType(body.__code__, dict(body.__globals__, prepared=command_prepared),
        body.__name__, body.__defaults__, body.__closure__)
    function.__kwdefaults__ = body.__kwdefaults__
    return function()


if __name__ == '__main__': main()
