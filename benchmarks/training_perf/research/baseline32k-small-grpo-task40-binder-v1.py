"""Default-off canonical TRAIN40 leaves over the immutable 32K K6 entry.

Task selection, published reset and earned native reference grader are pinned.
Original actor, tools, objective, rewards and fresh six-row identity remain.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASK = 'rich_3468'
SOURCE = HERE/'e2b_public_episode_v1.py'
UPSTREAM = ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task40-reset-v1/upstream-commit.json'
SELECTION = HERE/'baseline32k-small-grpo-task40-selection-v1.json'
RESET = UPSTREAM.with_name('result.json')
CONTROL = ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task40-grader-v1/result.json'
ENTRY = HERE/'baseline32k-small-grpo-cycle-entry-v1.py'
CLASSIFIER = HERE/'baseline32k-small-grpo-cycle-reward-classification-v1.py'
EPISODE = HERE/'e2b_next_TRAIN31_episode_resume_20261009_v1.py'
IMAGE = HERE/'e2b_next_TRAIN31_image_alias_resume_20261009_v1.py'
SNAPSHOT = 'd3463cbf7de5e600c583b7ae4c4e9b69f6a53427e7657b1786503ab329804cd1'
BASE = 'ae15db600976a7999d21653002f338d0761b180c'
HEAD = 'fcef37bb822199c9cff89a41d390be13771a5076'
TREE = 'e703f8c71433f626fa299d710cd3fb9bf8432d75'
PINS = {
    ENTRY: '2e73cb461b913a0bcf8417d7f6aa227340ef91b9a56365dd4a38c1ad56c16978',
    SOURCE: 'e9b2411a09bfe79cbc049e59ac89327825b763533e088f64fb894f43576ea418',
    CLASSIFIER: '5a4a49ea73367240be8b0961369ecda7c10eb00b24ffecd59005d37dbf1a0b77',
    EPISODE: 'a838d2622f7862d9f742c98997f3f11bcccc0b861e9e78f216deffa738f9808f',
    IMAGE: '8dd64f7dd759c042e508bede1406dedad0ad48fdd4396d3d556bc28a98c25996',
    UPSTREAM: '4816f22b0297c34872ee22f03098e718fa6f5eaa65e10811ff8a6424b58a4e2c',
    SELECTION: '084842abdc20442287e4726e7db7bd109f37a9051b0960e9f299ef4e75aaf947',
    RESET: '0f9af10cc5d8397088b47bec1deb6ba729c0a7761a40c10e9e278694ad16832e',
    CONTROL: '1eec27b7f4accb4aa9f2b1f3eec78ebab31392bd555cbcfa588c15ac832fe7f0',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(path):
    require(sha(path) == PINS[path], 'Immutable task40 source/control changed: '+str(path))
    return Path(path).read_text()


def change(code, pairs):
    original = code
    for before, after in pairs:
        require(code.count(before) == 1, 'Unique task40 source seam required: '+before)
        code = code.replace(before, after, 1)
    inverse = code
    for before, after in reversed(pairs):
        require(inverse.count(after) == 1, 'Unique task40 source inverse required')
        inverse = inverse.replace(after, before, 1)
    require(inverse == original, 'Whole original source inverse failed')
    ast.parse(code)
    return code


def task_gate(packet):
    spec, reset, control = (json.loads(pinned(p)) for p in (SELECTION, RESET, CONTROL))
    for path in (SELECTION, RESET, CONTROL, UPSTREAM, Path(__file__).resolve()):
        require(packet['source_sha256'].get(str(path)) == sha(path), 'Root task40 closure is incomplete')
    require(all(packet['source_sha256'].get(path) == digest for path, digest in spec['sources'].items()),
            'Canonical selection sources differ from the root-reviewed closure')
    require(spec['task_number'] == 40 and spec['instance_id'] == packet['task_id'] == TASK
            and spec['selected_partition_roles'] == ['train'] and spec['selected_task_outcomes_read'] is False
            and spec['seeds'] == packet['seeds'] == list(range(731731, 731737)) and spec['group_size'] == 6
            and reset['passed'] is True and reset['snapshot_sha256'] == packet['identity']['snapshot_sha256'] == SNAPSHOT
            and control['passed'] is True and control['instance_id'] == TASK and control['task_number'] == 40
            and control['results']['reference']['resolved'] is True
            and control['results']['reference']['pytest_exit_code'] == 0,
            'Exact independent TRAIN40 selection/reset/earned grader required')
    binding, budget = packet['baseline_binding'], packet['rollout_budget']
    require('resume_epoch' not in binding and packet['learner_sequence_max'] == 32768
            and [packet[k] for k in ('episode_timeout_seconds', 'parent_timeout_seconds',
                                    'update_timeout_seconds', 'restore_timeout_seconds')] == [120, 3300, 900, 180]
            and [budget[k] for k in ('max_steps', 'max_output_tokens', 'tool_timeout_seconds',
                                    'episode_timeout_seconds', 'parent_timeout_seconds')] == [8, 512, 30, 120, 3300]
            and binding['collector_process_timeout_seconds'] == 360
            and binding['original_diagnostic_episode_timeout_seconds'] == 120
            and all(binding[k] is False for k in ('numerical_qualified', 'pilot_quality_qualified', 'broader_quality_qualified')),
            'Fresh original K6/32K/360 lifetime and provisional qualification must remain explicit')
    return spec


def episode():
    code = change(pinned(EPISODE), [
        ("UPSTREAM = Path(__file__).with_name('e2b-next-TRAIN31-upstream-commit-resume-20261009-v1.json')", 'UPSTREAM = Path('+repr(str(UPSTREAM))+')'),
        ("UPSTREAM_SHA = 'e1e0cfb781b5176de5eacf502dd77f4b6b5c7685f8e24656c65f754f4f43b1f3'", 'UPSTREAM_SHA = '+repr(PINS[UPSTREAM])),
        ("BASE = '0bdc3ca3732e3742e094bea2b320e9774659ac38'", 'BASE = '+repr(BASE)),
        ("HEAD = '8704f8553a3721c8d1bb7f2a1c82b93212d2d429'", 'HEAD = '+repr(HEAD)),
        ("TREE = 'e6c67f698b67516d88aec1641b788d0dafa8cffe'", 'TREE = '+repr(TREE)),
        ("SNAPSHOT_SHA = '3d41f5bc2078d5273755832584039823e20aa05c6c8528b93da61a628b3cbeb2'", 'SNAPSHOT_SHA = '+repr(SNAPSHOT)),
        ("task['instance_id'] == 'fastapi_9425'", "task['instance_id'] == 'rich_3468'")])
    module = ModuleType('_task40_published_snapshot_episode')
    module.__file__ = str(Path(__file__).resolve())
    exec(compile(code, str(EPISODE)+':task40', 'exec'), vars(module))
    return module


def verify_snapshot_reset(*args, **kwargs):
    return episode().verify_snapshot_reset(*args, **kwargs)


def module_source():
    pinned(SOURCE)
    return episode().module_source()


def bind_runner(runner):
    pinned(IMAGE)
    from e2b_next_TRAIN31_image_alias_resume_20261009_v1 import bind_runner as original
    original(runner)


def classifier():
    code = change(pinned(CLASSIFIER), [
        ("CONTROL = ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task31-grader-v2/result.json'", 'CONTROL = '+repr(str(CONTROL))),
        ("CONTROL_SHA = '35a09031c1519cfb1f01ee5b0e0c88d139fb1784f39afdf35630a32243078d2a'", 'CONTROL_SHA = '+repr(PINS[CONTROL])),
        ("ORIGINAL_HEAD = '8704f8553a3721c8d1bb7f2a1c82b93212d2d429'", 'ORIGINAL_HEAD = '+repr(HEAD)),
        ("control['task_id'] == 'fastapi_9425'", "control['instance_id'] == 'rich_3468'"),
        ("control['task_number'] == 31", "control['task_number'] == 40"),
        ("control['original_grader_source_sha256']", "control['original_runner_sha256']"),
        ("control['original_grading_semantics_unchanged']", "control['original_semantics_unchanged']"),
        ("control['image_alias']", "'gemma-swe-sandbox:public'"),
        ("import_module('baseline32k-small-grpo-cycle-reward-classification-v1')",
         "import_module('baseline32k-small-grpo-task40-binder-v1')")])
    module = ModuleType('_task40_original_candidate_error')
    module.__file__ = str(Path(__file__).resolve())
    exec(compile(code, str(CLASSIFIER)+':task40', 'exec'), vars(module))
    module.CONTROL = CONTROL
    return module


def classify(**kwargs):
    return classifier().classify(**kwargs)


def source_links(run_dir):
    return classifier().source_links(run_dir)


def create_entry():
    code = change(pinned(ENTRY), [
        ("TASK = 'fastapi_9425'", "TASK = 'rich_3468'"),
        ('        from e2b_next_TRAIN31_group_resume_20261009_v1 import task_gate', '        task_gate = _task40_gate'),
        ('    from e2b_next_TRAIN31_image_alias_resume_20261009_v1 import bind_runner', '    bind_runner = _task40_bind_runner'),
        ("    episode = HERE/'e2b_next_TRAIN31_episode_resume_20261009_v1.py'", '    episode = _TASK40_EPISODE'),
        ('"packet[\'task_id\'] == \'fastapi_9425\'"', '"packet[\'task_id\'] == \'rich_3468\'"'),
        ('"packet[\'task_id\']==\'fastapi_9425\'"', '"packet[\'task_id\']==\'rich_3468\'"'),
        ('"+\'-fastapi_9425\'"', '"+\'-rich_3468\'"')])
    module = ModuleType('_task40_original_baseline_entry')
    module.__file__ = str(ENTRY)
    module.__dict__.update(_task40_gate=task_gate, _task40_bind_runner=bind_runner,
                           _TASK40_EPISODE=Path(__file__).resolve())
    exec(compile(code, str(ENTRY)+':task40', 'exec'), vars(module))
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    if not getattr(eight.episode_source, '_task40_candidate_guard', False):
        original = eight.episode_source
        def episode_source(source):
            return classifier().episode_source(original(source))
        episode_source._task40_candidate_guard = True
        eight.episode_source = episode_source
    return module


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"task40_actor_outcomes":0}')
