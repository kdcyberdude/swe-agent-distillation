"""Original supervisor with append-only epoch2 retry admission metadata."""
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_TRAIN7_supervisor_v2_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != '2719ae8f4dac6d647976a8ed7609092e8fb6456ffb7eead3311c2efeb4b96a84':
    raise ValueError('Frozen original task7 supervisor changed')


def prepared(epoch):
    namespace = prior.prepared(epoch)
    if epoch != 2:
        return namespace
    prefix = prior.names(2)
    namespace.update(__file__=str(Path(__file__).resolve()),
        PREPARATION=Path(__file__).resolve().parent / (prefix + '-preparation-v3.json'))
    old = prefix + '-admitted-plan-v3.json'
    new = prefix + '-admitted-plan-v4.json'
    seams = 0
    for name, function in list(namespace.items()):
        if not isinstance(function, FunctionType) or function.__globals__ is not namespace:
            continue
        count = function.__code__.co_consts.count(old)
        if not count:
            continue
        constants = tuple(new if value == old else value for value in function.__code__.co_consts)
        code = function.__code__.replace(co_consts=constants)
        inverse = code.replace(co_consts=tuple(old if value == new else value for value in constants))
        if inverse != function.__code__ or code.co_code != function.__code__.co_code:
            raise ValueError('Original code differs outside exact admission route')
        replacement = FunctionType(code, namespace, function.__name__, function.__defaults__, function.__closure__)
        replacement.__kwdefaults__ = function.__kwdefaults__
        namespace[name] = replacement
        seams += count
    if seams != 1:
        raise ValueError('Exactly one epoch2 retry admission metadata route required: ' + str(seams))
    namespace['_epoch2_retry_metadata_seams'] = seams
    return namespace


def main():
    namespace = dict(prior.main.__globals__, prepared=prepared)
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__':
    main()
