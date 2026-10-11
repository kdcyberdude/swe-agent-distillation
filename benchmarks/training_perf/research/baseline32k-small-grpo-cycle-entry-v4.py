"""Resume actual task31 prefix rows, preserving each recorded actor epoch.

The original collector and learner retain their math and resource gates.
Only child routes, proved candidate-error classification and prefix reuse bind.
"""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load(name):
    path = HERE/name
    spec = importlib.util.spec_from_file_location('_resume_'+path.stem.replace('-','_'),path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure():
    deadline = load('baseline32k-small-grpo-cycle-deadline-v2.py')
    entry = deadline.load_entry()
    resume = load('baseline32k-small-grpo-cycle-resume-epoch-v1.py')
    classifier = __import__('baseline32k-small-grpo-cycle-reward-classification-v1')
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    original_episode_source = eight.episode_source
    eight.episode_source = lambda code: classifier.episode_source(original_episode_source(code))
    original_install, original_prepared = entry.install, entry.prepared

    def install(module, packet):
        admission, learner = original_install(module,packet)
        resume.bind_core(learner.core(),packet)
        return admission, learner

    def prepared(packet):
        runtime = deadline.bind(original_prepared(packet),packet)
        scope = runtime.main.__globals__
        entry.require(runtime.Parent._collect.__globals__ is scope
            and runtime.Parent._learner_phase.__globals__ is scope,
            'Actual original collector and learner routes must share parent globals')
        entry.require(Path(scope['__file__']) == deadline.ENTRY
            and Path(scope['LEARNER']) == HERE/'baseline32k-small-grpo-cycle-learner-v1.py',
            'Original frozen child routes changed before explicit continuation binding')
        scope['__file__'] = str(Path(__file__).resolve())
        scope['LEARNER'] = HERE/'baseline32k-small-grpo-cycle-learner-v4.py'
        return resume.bind_parent(runtime,packet)

    entry.install, entry.prepared = install, prepared
    return entry


def main():
    if not any(flag in sys.argv[1:] for flag in ('--run','--collector','--phase')):
        print('{"default_off":true,"GPU_calls":0,"retained_attempts_recollected":false}')
        return
    sys.path.insert(0,str(HERE))
    configure().main()


if __name__ == '__main__':
    main()
