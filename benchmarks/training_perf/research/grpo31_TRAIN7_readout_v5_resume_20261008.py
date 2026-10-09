"""Unchanged original audit/CURRENT math with epoch2 retry metadata routes."""
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_TRAIN7_readout_v4_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != '97185005bdc93aa798c5cf6d4a3179ec65b67914bdfa94cd7a9ff53e988bb4cd':
    raise ValueError('Frozen original task7 reader changed')


def prepared(epoch):
    namespace = prior.prepared(epoch)
    if epoch != 2:
        return namespace
    prefix = prior.supervisor.names(2)
    namespace.update(GPU_PLAN=prior.HERE / (prefix + '-admitted-plan-v4.json'),
        GPU_PREP=prior.HERE / (prefix + '-preparation-v3.json'),
        MANIFEST_PREP=prior.HERE / (prefix + '-manifest-preparation-v3.json'),
        JOB=prior.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch2_resume_20261008_v3')
    function = namespace['archive_gate']
    old = 'grpo31_TRAIN7_supervisor_v2_resume_20261008.py'
    new = 'grpo31_TRAIN7_supervisor_v3_resume_20261008.py'
    if function.__code__.co_consts.count(old) != 1:
        raise ValueError('Exactly one original worker archive metadata guard')
    constants = tuple(new if value == old else value for value in function.__code__.co_consts)
    code = function.__code__.replace(co_consts=constants)
    if code.replace(co_consts=tuple(old if value == new else value for value in constants)) != function.__code__:
        raise ValueError('Archive gate differs outside exact worker identity')
    namespace['archive_gate'] = FunctionType(code, namespace, function.__name__, function.__defaults__, function.__closure__)
    return namespace


def actual_path(spec, mode, epoch):
    if epoch != 2:
        return prior.actual_path(spec, mode, epoch)
    path = prior.actual_path(spec, mode, epoch)
    return path.with_name(path.name.replace('-admitted-plan-v5.json', '-admitted-plan-v6.json'))


def admission(spec, path, mode, epoch):
    if epoch != 2:
        return prior.admission(spec, path, mode, epoch)
    function = prior.admission
    old, new = '-preparation-v4.json', '-preparation-v5.json'
    if function.__code__.co_consts.count(old) != 1:
        raise ValueError('Exactly one original CPU held metadata route')
    constants = tuple(new if value == old else value for value in function.__code__.co_consts)
    code = function.__code__.replace(co_consts=constants)
    if code.replace(co_consts=tuple(old if value == new else value for value in constants)) != function.__code__:
        raise ValueError('CPU admission differs outside exact held route')
    namespace = dict(function.__globals__, actual_path=actual_path)
    return FunctionType(code, namespace, function.__name__, function.__defaults__, function.__closure__)(spec, path, mode, epoch)


def main():
    namespace = dict(prior.main.__globals__, prepared=prepared, admission=admission)
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__':
    main()
