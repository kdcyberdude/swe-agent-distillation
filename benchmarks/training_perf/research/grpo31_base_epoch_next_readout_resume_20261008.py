"""Default-off strict next original episode/CURRENT export; no epoch rebinding."""
import argparse
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import grpo31_base_epoch_group_readout_resume_20261008 as prior
import grpo31_base_epoch_next_supervisor_resume_20261008 as supervisor

HERE = Path(__file__).resolve().parent
SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '0130da4a85e9e70594734a74158e89dd5df98ed11d2a1301705d1e91892ee6fb'


def tree(index):
    prefix = supervisor.names(index)
    result = copy.deepcopy(prior._tree)
    replacements = {
        'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed1_resume_20261008_v2':
            'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed' + str(index) + '_resume_20261008_v2',
        'grpo31-base-epoch-group-seed1-resume-20261008-admitted-plan-v2.json': prefix + '-admitted-plan-v2.json',
        'grpo31-base-epoch-group-seed1-resume-20261008-preparation-v1.json': prefix + '-preparation-v1.json',
        'grpo31-base-epoch-group-seed1-resume-20261008-manifest-preparation-v1.json': prefix + '-manifest-preparation-v1.json',
        'grpo31-base-epoch-group-seed1-resume-20261008-readout-preparation-v1.json': prefix + '-readout-preparation-v1.json',
        'grpo31_base_epoch_group_supervisor_resume_20261008.py': 'grpo31_base_epoch_next_supervisor_resume_20261008.py'}
    seams = {key: 0 for key in replacements}
    seams.update(index_manifest=0, index_result=0, index_rows=0, index_seeds=0)
    for node in ast.walk(result):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            seams[node.value] += 1; node.value = replacements[node.value]
        if isinstance(node, ast.Compare) and ast.unparse(node) == "manifest['bounded_attempt_index'] == 1":
            node.comparators[0].value = index; seams['index_manifest'] += 1
        if isinstance(node, ast.Compare) and ast.unparse(node) == "actual['rollout_index'] == 1":
            node.comparators[0].value = index; seams['index_result'] += 1
        if isinstance(node, ast.Subscript) and ast.unparse(node) == "manifest['episodes'][1]":
            node.slice.value = index; seams['index_rows'] += 1
        if isinstance(node, ast.Subscript) and ast.unparse(node) == "plan['seeds'][1]":
            node.slice.value = index; seams['index_seeds'] += 1
    if not (all(seams[key] == 1 for key in replacements)
            and all(seams[key] == 1 for key in ('index_manifest', 'index_result', 'index_rows'))
            and seams['index_seeds'] == 4):
        raise ValueError('Exact next original strict reader routes differ: ' + repr(seams))
    return ast.fix_missing_locations(result), seams, replacements


def export_source(index):
    supervisor.names(index)
    code = inspect.getsource(prior.assess_export)
    replacements = (
        ('import grpo31_base_epoch_group_supervisor_resume_20261008 as supervisor',
         'import grpo31_base_epoch_next_supervisor_resume_20261008 as supervisor'),
        ("attempt_index=1,seed=plan['seeds'][1]", "attempt_index=_index,seed=plan['seeds'][_index]"),
        ('binder.validate_attempt(value,1,', 'binder.validate_attempt(value,_index,'),
        ("binder.epoch_identity(binding)!=binder.epoch_identity(prior_group['per_attempt_epochs'][0]['binding'])",
         "all(binder.epoch_identity(binding)!=binder.epoch_identity(epoch['binding']) for epoch in prior_group['per_attempt_epochs'])"),
        ("'COMPLETED_ORIGINAL_SEED1_EPISODE_DIAGNOSTIC'", "'COMPLETED_ORIGINAL_SEED'+str(_index)+'_EPISODE_DIAGNOSTIC'"),
        ("'Only original successful seed1 objects are retained; CPU export creates no new rollouts. Actual GPU attempt1 retained independently of archived attempt0.'",
         "'Only original successful attempt'+str(_index)+' objects are retained; CPU export creates no new rollouts. Every prior attempt and its distinct owner epoch remain immutable.'"),
        ("'Actual seed1 prelaunch prior partial handoff differs'", "'Actual latest-prefix prelaunch handoff differs'"),
        ("'Same original BASE policy, explicitly distinct fresh seed1 owner epoch required'", "'Same original BASE policy, new epoch distinct from every admitted prior attempt required'"),
    )
    for before, after in replacements:
        if code.count(before) != 1:
            raise ValueError('Unique next strict case/CURRENT export seam changed: ' + before)
        code = code.replace(before, after)
    return code, replacements


def prepared(index):
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen seed1 original strict readout changed')
    source_tree, _, _ = tree(index)
    source_tree.body = [node for node in source_tree.body
        if not (isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'")]
    namespace = {**vars(prior), '__name__': '_grpo31_next_original_readout', '__file__': str(Path(__file__).resolve())}
    exec(compile(source_tree, __file__, 'exec'), namespace)
    namespace.update(_assess=namespace['assess'], _index=index,
                     ADMITTED=HERE/(supervisor.names(index)+'-readout-admitted-plan-v2.json'))
    code, _ = export_source(index)
    exec(compile(code, __file__ + ':next original CURRENT export', 'exec'), namespace)
    # Recompile the unchanged exact CPU admission body into these actual route
    # globals; direct delegation would retain its old seed1 ADMITTED pointer.
    exec(compile(inspect.getsource(prior.admission), __file__ + ':unchanged CPU admission', 'exec'), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"payload_reads":0}')
        return
    if args.plan is None or args.output is None:
        raise ValueError('Root CPU plan/fresh output required')
    began = time.monotonic()
    if not (0 < len(os.sched_getaffinity(0)) <= 2):
        raise ValueError('At most two inherited CPU readout cores required')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original110s strict readout cap')))
    signal.alarm(110)
    spec = json.loads(args.plan.read_text()); index = spec['bounded_attempt_index']
    namespace = prepared(index)
    if args.output.resolve().parent != HERE or args.output.exists():
        raise ValueError('Append-only research output required')
    namespace['admission'](spec, namespace['read'](namespace['CPU_PREP']), args.plan)
    namespace.update(args_plan=args.plan, args_output=args.output)
    result = namespace['assess_export'](spec)
    if any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')):
        raise ValueError('Readout must remain stdlib-only')
    result['CPU_resources'] = dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_calls=0,services=0,framework_imports=0)
    if result['CPU_resources']['wall_seconds'] > 110 or result['CPU_resources']['peak_RSS_bytes'] > 2*2**30:
        raise ValueError('Strict CPU readout budget exceeded')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(status=result['status'],attempt_index=index,calls=len(result['calls']),
                         actions=result['episode']['all_agent_actions'],optimizer_admission=False)))


if __name__ == '__main__':
    main()
