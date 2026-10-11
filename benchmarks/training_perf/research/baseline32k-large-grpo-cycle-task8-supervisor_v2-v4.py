"""Original4GiB collector with one actual binding handoff to its queue parent."""
import json
import os
from pathlib import Path
import time
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v3')
names, prescribed_gate = prior.names, prior.prescribed_gate
HERE = Path(__file__).resolve().parent


def prepared(epoch):
    namespace = prior.prepared(epoch)
    namespace.update(__file__=str(Path(__file__).resolve()),
        PREPARATION=HERE / (names(epoch) + '-preparation-v5.json'))
    function = namespace['queue_admission']
    before, after = names(epoch) + '-admitted-plan-v4.json', names(epoch) + '-admitted-plan-v5.json'
    if function.__code__.co_consts.count(before) != 1:
        raise ValueError('Exactly one fresh original collector AP path')
    code = function.__code__.replace(co_consts=tuple(after if value == before else value
                                                   for value in function.__code__.co_consts))
    bound = FunctionType(code, namespace, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    namespace['queue_admission'] = bound
    original_binding = namespace['runtime_binding']

    def runtime_binding(manifests, owners):
        value = original_binding(manifests, owners)
        directory = Path(os.environ['BASELINE32K_LARGE_PARENT_HANDOFF'])
        config = json.loads((directory / 'config.json').read_text())
        if config['parent_pid'] != os.getppid() or config['token'] != os.environ['BASELINE32K_LARGE_PARENT_TOKEN']:
            raise ValueError('Actual source-bound queue parent handoff required')
        fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
        request = dict(token=config['token'], actual_collector_pid=os.getpid(),
            actual_collector_start_ticks=int(fields[19]), actual_parent_pid=os.getppid(),
            actual_service_binding=value, actual_collector_source=__file__,
            RLIMIT_AS=__import__('resource').getrlimit(__import__('resource').RLIMIT_AS))
        with (directory / 'request.json').open('x') as stream:
            json.dump(request, stream, indent=2, allow_nan=False); stream.write('\n')
        deadline = time.monotonic() + 180
        while not (directory / 'ready.json').exists() and time.monotonic() < deadline:
            if os.getppid() != config['parent_pid']:
                raise ValueError('Actual queue parent ended before counters became ready')
            time.sleep(.05)
        if not (directory / 'ready.json').exists():
            raise TimeoutError('Original collector actual counter handoff180s exceeded')
        ready = json.loads((directory / 'ready.json').read_text())
        if not (ready['counter_ready'] is True and ready['token'] == config['token']
            and ready['actual_collector_pid'] == os.getpid()
            and ready['actual_collector_start_ticks'] == int(fields[19])):
            raise ValueError('Actual six-card counter readiness does not bind this collector')
        return value

    namespace['runtime_binding'] = runtime_binding
    return namespace


def main():
    body = prior.prior.prior.main
    namespace = dict(body.__globals__, prepared=prepared)
    function = FunctionType(body.__code__, namespace, body.__name__, body.__defaults__, body.__closure__)
    function.__kwdefaults__ = body.__kwdefaults__
    return function()


if __name__ == '__main__': main()
