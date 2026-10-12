"""Fresh original TRAIN49 K6 cycle carrying the prior earned zero-skip state."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load(name):
    path = HERE/name
    spec = importlib.util.spec_from_file_location('_task49_'+path.stem.replace('-','_'),path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure():
    deadline = load('baseline32k-small-grpo-cycle-deadline-v2.py')
    binder = load('baseline32k-small-grpo-task49-binder-v1.py')
    carry = load('baseline32k-small-grpo-task49-carry-state-v1.py')
    entry = binder.create_entry()
    original_install, original_prepared = entry.install, entry.prepared

    def install(module, packet):
        admission, learner = original_install(module, packet)
        return admission, carry.bind(learner, packet)

    def prepared(packet):
        runtime = deadline.bind(original_prepared(packet), packet)
        scope = runtime.main.__globals__
        entry.require(runtime.Parent._collect.__globals__ is scope
            and runtime.Parent._learner_phase.__globals__ is scope,
            'Actual original collector and learner routes must share parent globals')
        entry.require(Path(scope['__file__']) == deadline.ENTRY
            and Path(scope['LEARNER']) == HERE/'baseline32k-small-grpo-cycle-learner-v1.py',
            'Original frozen child routes changed before task49 binding')
        scope['__file__'] = str(Path(__file__).resolve())
        scope['LEARNER'] = HERE/'baseline32k-small-grpo-cycle-learner-v13.py'
        return runtime

    entry.install, entry.prepared = install, prepared
    return entry


def main():
    if not any(flag in sys.argv[1:] for flag in ('--run','--collector','--phase')):
        print('{"default_off":true,"GPU_calls":0,"fresh_task49":true,"prior_state_restored":false}')
        return
    sys.path.insert(0,str(HERE))
    configure().main()


if __name__ == '__main__':
    main()
