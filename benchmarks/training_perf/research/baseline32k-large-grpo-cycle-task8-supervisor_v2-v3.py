"""Fresh task8 source/AP paths after zero-attempt collector setup failures."""
from pathlib import Path
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v2')
names, prescribed_gate = prior.names, prior.prescribed_gate
HERE = Path(__file__).resolve().parent


def prepared(epoch):
    if epoch != 0:
        raise ValueError('Actual unchanged all-pending task8 epoch0 only')
    namespace = prior.prepared(epoch)
    namespace.update(__file__=str(Path(__file__).resolve()),
        PREPARATION=HERE / (names(epoch) + '-preparation-v4.json'))
    function = namespace['queue_admission']
    before, after = names(epoch) + '-admitted-plan-v3.json', names(epoch) + '-admitted-plan-v4.json'
    if function.__code__.co_consts.count(before) != 1:
        raise ValueError('Exactly one original root phase AP route')
    code = function.__code__.replace(co_consts=tuple(after if value == before else value
                                                   for value in function.__code__.co_consts))
    if code.replace(co_consts=function.__code__.co_consts) != function.__code__:
        raise ValueError('Original phase admission inverse outside fresh metadata route')
    bound = FunctionType(code, namespace, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    namespace['queue_admission'] = bound
    return namespace


def main():
    body = prior.prior.main
    namespace = dict(body.__globals__, prepared=prepared)
    function = FunctionType(body.__code__, namespace, body.__name__, body.__defaults__, body.__closure__)
    function.__kwdefaults__ = body.__kwdefaults__
    return function()


if __name__ == '__main__': main()
