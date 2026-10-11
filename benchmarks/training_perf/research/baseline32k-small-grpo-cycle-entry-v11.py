"""Continue paid task46 logicalcycle10 with exact old0-4 and only new5.

All original actor, objective, state carry, deadline, ownership and numerical
gates remain. Source metadata normalization is private to the original task gate.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load(name):
    path = HERE/name
    spec = importlib.util.spec_from_file_location('_task46_prefix04_'+path.stem.replace('-', '_'), path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def configure():
    entry = load('baseline32k-small-grpo-cycle-entry-v9.py').configure()
    resume = load('baseline32k-small-grpo-task46-resume-epoch-v1.py')
    original_task_gate = entry._task46_gate
    original_install, original_prepared = entry.install, entry.prepared

    def task_gate(packet):
        ref = packet['baseline_binding']['resume_epoch']['prefix']
        path = Path(ref['path'])
        entry.require(path.is_absolute() and path.stat().st_size <= 2**20
            and hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256']
            and packet['source_sha256'].get(str(path)) == ref['sha256'], 'Exact root-produced task46 prefix metadata required')
        prefix = json.loads(path.read_text())
        entry.require(prefix['schema'] == 'baseline32k_small_GRPO_task46_actual_prefix04_epoch_resume_v1'
            and prefix['status'] == 'ACTUAL_TASK46_PREFIX04_RETAINED_NATIVE_CLASSIFICATION_QUALIFIED'
            and prefix['logical_cycle_id'] == packet['cycle_id'] == 'baseline32k_small_TRAIN46_K6_20261011_v10'
            and prefix['completed_indices'] == list(range(5)) and prefix['pending_indices'] == [5]
            and prefix['common_policy'] == resume.module().policy(packet['identity'])
            and packet['source_sha256'].get(str(Path(resume.__file__).resolve()))
                == hashlib.sha256(Path(resume.__file__).read_bytes()).hexdigest(),
            'Only original same-policy task46 paid prefix may continue')
        normalized = copy.deepcopy(packet)
        normalized['baseline_binding'].pop('resume_epoch')
        return original_task_gate(normalized)

    def install(module, packet):
        admission, learner = original_install(module, packet)
        resume.bind_core(learner.core(), packet)
        return admission, learner

    def prepared(packet):
        runtime = original_prepared(packet)
        scope = runtime.main.__globals__
        entry.require(runtime.Parent._collect.__globals__ is runtime.Parent._learner_phase.__globals__ is scope
            and Path(scope['__file__']) == HERE/'baseline32k-small-grpo-cycle-entry-v9.py'
            and Path(scope['LEARNER']) == HERE/'baseline32k-small-grpo-cycle-learner-v9.py',
            'Actual frozen9 parent collector/learner child routes changed')
        scope['__file__'] = str(Path(__file__).resolve())
        scope['LEARNER'] = HERE/'baseline32k-small-grpo-cycle-learner-v11.py'
        return resume.bind_parent(runtime, packet)

    entry._task46_gate, entry.install, entry.prepared = task_gate, install, prepared
    entry._task46_resume_leaf = resume
    return entry


def main():
    if not any(flag in sys.argv[1:] for flag in ('--run', '--collector', '--phase')):
        print('{"default_off":true,"GPU_calls":0,"retained_indices":[0,1,2,3,4],"new_indices":[5]}')
        return
    sys.path.insert(0, str(HERE))
    configure().main()


if __name__ == '__main__':
    main()
