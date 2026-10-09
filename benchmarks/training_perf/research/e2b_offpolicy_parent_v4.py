"""Combined collector-only environment and exact E2B32768-context repair.

Pinned V3 lifecycle, published reset, actor and learner are reused. The existing
agent-env runs only CPU collection; a bounded import/config/signature check
finishes before actor startup. No shared runner/context source is modified.
"""
import ast
from contextlib import redirect_stdout
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from e2b_offpolicy_admission_v1 import load, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = HERE/'e2b_offpolicy_parent_v3.py'
SOURCE_SHA = '37673c5b4e9e2f92b5bf9661fef051a6e01e9b4370ebcc4ab2d3e9f5a208904d'
EPISODE = HERE/'e2b_public_episode_v2.py'
EPISODE_SHA = '6a5418398804b145c14f8dc7859b8860aa128edaa6c48112fa0ea834ccc55cb8'
CONTEXT = ROOT/'benchmarks/resum_context.py'
CONTEXT_SHA = '397465121605210b0683fc3fcc111ce2d797be681383d5d61cef7d66e87b0c4a'
RUNNER = ROOT/'benchmarks/run_one.py'
RUNNER_SHA = '83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863'
COLLECTOR_PYTHON = ROOT/'benchmarks/agent-env/bin/python'


def context_source():
    require(sha(CONTEXT) == CONTEXT_SHA, 'Pinned original context changed')
    code = CONTEXT.read_text()
    for before, after in (('if lab_exact_ceiling and context != 65536:', 'if lab_exact_ceiling and context != 32768:'),
                          ('Lab exact-token mode requires a 65,536-token context', 'E2B exact-token mode requires a 32,768-token context')):
        require(code.count(before) == 1, 'Original exact-ceiling seam changed')
        code = code.replace(before, after)
    return code


def context_class():
    namespace = {'__name__': '_e2b_exact32768_context', '__file__': str(CONTEXT)}
    exec(compile(context_source(), str(CONTEXT)+':E2B32768-only', 'exec'), namespace)
    return namespace['ContextManager']


def bind_runner(runner):
    require(sha(RUNNER) == RUNNER_SHA and Path(runner.__file__) == RUNNER, 'Pinned original private runner required')
    code = inspect.getsource(runner.run_mini)
    before = 'from resum_context import ContextManager'
    require(code.count(before) == 1, 'Original run_mini context seam changed')
    runner.__dict__['_E2BContextManager'] = context_class()
    exec(compile(code.replace(before, 'ContextManager = _E2BContextManager'), str(RUNNER)+':E2B-context-binding', 'exec'), runner.__dict__)


def collector_run(packet, attempt, output):
    require(sha(EPISODE) == EPISODE_SHA, 'Published snapshot collector changed')
    episode = load(EPISODE, '_e2b_context_snapshot_basis')
    code = episode.module_source()
    before = '    spec.loader.exec_module(runner)\n'
    require(code.count(before) == 1, 'Private runner load seam changed')
    code = code.replace(before, before+'    bind_runner(runner)\n')
    sources = 'RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE,'
    require(code.count(sources) == 1, 'Original collector source-map seam changed')
    code = code.replace(sources,
                        'RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, CONTEXT_SOURCE, EPISODE_SOURCE,')
    namespace = {'__name__': '_e2b_collector32768', '__file__': str(Path(__file__).resolve()),
        'verify_snapshot_reset': episode.verify_snapshot_reset, 'ORIGINAL_EPISODE': episode.SOURCE,
        'UPSTREAM_EVIDENCE': episode.UPSTREAM, 'CONTEXT_SOURCE': CONTEXT, 'EPISODE_SOURCE': EPISODE, 'bind_runner': bind_runner}
    exec(compile(code, str(EPISODE)+':collector-context', 'exec'), namespace)
    from e2b_public_episode_worker_v2 import prepared as original_collector
    from e2b_offpolicy_learner_v1 import core, preflight
    original = original_collector()
    original.core, original.preflight, original.collect_attempt = core, preflight, namespace['collect_attempt']
    return original.run(packet, attempt, output)


def cpu_preflight(packet):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    import litellm
    from minisweagent.agents import get_agent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments import get_environment
    from minisweagent.models import get_model
    from minisweagent.models.utils.actions_toolcall import BASH_TOOL
    from e2b_chat_capture_v1 import Capture
    require(Path(sys.executable) == COLLECTOR_PYTHON and 'torch' not in sys.modules,
            'Existing CPU-only agent-env required')
    runner = load(RUNNER, '_e2b_runner_preflight'); bind_runner(runner)
    config = get_config_from_spec(ROOT/'benchmarks/vendor/mini-swe-agent/src/minisweagent/config/benchmarks/swebench.yaml')
    require(all(key in config for key in ('agent', 'model', 'environment')), 'Original mini-SWE config missing')
    context_class()(model=packet['identity']['actor_alias'], policy_base='gemma-4-E2B-it',
        tokenize_base=packet['actor']['endpoint'], run_dir=Path('/unused'), mode='summary', context=32768,
        max_output_tokens=512, threshold=16384, summary_max_tokens=512, temperature=1., top_p=1.,
        seed=packet['seeds'][0], tool_schema=BASH_TOOL, prepare_messages=lambda x:x,
        model_query=None, summary_query=None, lab_exact_ceiling=True)
    inspect.signature(runner.run_mini).bind({}, 'mini-swe-agent', 'gemma-4-E2B-it', packet['actor']['endpoint'],
        32768, Path('/unused'), Path('/unused'), tokenize_base=packet['actor']['endpoint'], history_mode='summary',
        max_output_tokens=512, temperature=1., top_p=1., seed=packet['seeds'][0], max_steps=2,
        tool_timeout_seconds=30, compaction_threshold=16384, summary_max_tokens=512, capture_training_data=True,
        rollout_id='metadata-only', checkpoint_id=packet['identity']['policy_checkpoint'],
        served_model_alias=packet['identity']['actor_alias'], summary_model_alias='gemma-4-E2B-it',
        policy_version=packet['identity']['policy_version'], summary_checkpoint_id=packet['identity']['base_checkpoint_sha256'])
    require(all(callable(f) for f in (get_agent, get_environment, get_model, Capture)), 'Actual runner/capture imports incomplete')
    return {'status': 'CPU_runner_preflight_pass', 'python': sys.executable, 'cores': sorted(os.sched_getaffinity(0)),
            'context': 32768, 'max_output': 512, 'Torch_imported': False,
            'model_HTTP_Docker_GPU_calls': 0, 'litellm_source': litellm.__file__}


def prepared():
    require(sha(SOURCE) == SOURCE_SHA, 'Immutable V3 parent changed')
    code = SOURCE.read_text()
    require(code.count('e2b_prospective_offpolicy_parent_v3') == 1, 'Original parent version seams changed')
    code = code.replace('e2b_prospective_offpolicy_parent_v3', 'e2b_prospective_offpolicy_parent_v4')
    namespace = {'__name__': '_e2b_combined_parent_v4', '__file__': str(Path(__file__).resolve())}
    exec(compile(code, str(SOURCE)+':combined-collector-repair', 'exec'), namespace)
    namespace['collector_run'] = collector_run
    runtime = namespace['prepared'](); globals_ = runtime.main.__globals__
    # Select agent-env only in the collector subprocess; actor/learner PYTHON stays unchanged.
    tree = ast.parse(load(HERE/'e2b_offpolicy_parent_v1.py', '_collector_argv_source').lifecycle_source())
    node = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'Parent'
                for n in c.body if isinstance(n, ast.FunctionDef) and n.name == '_collect')
    command = next(n for n in node.body if isinstance(n, ast.Assign) and n.targets[0].id == 'command')
    require(ast.unparse(command.value.elts[0]) == 'str(PYTHON)', 'Original collector interpreter seam changed')
    command.value.elts[0] = ast.parse('str(COLLECTOR_PYTHON)', mode='eval').body
    globals_['COLLECTOR_PYTHON'] = COLLECTOR_PYTHON
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(SOURCE)+':collector-interpreter', 'exec'), globals_)
    runtime.Parent._collect = globals_['_collect']
    original_admission = runtime.admission
    def admission(packet):
        require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in
                    (Path(__file__).resolve(), SOURCE, EPISODE, CONTEXT, COLLECTOR_PYTHON, ROOT/'benchmarks/agent-env/pyvenv.cfg')),
                'Complete combined collector/environment/context pins required')
        report = original_admission(packet)
        environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                       'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
        result = subprocess.run([str(COLLECTOR_PYTHON), str(Path(__file__).resolve()), '--cpu-preflight'],
            input=json.dumps(packet), capture_output=True, text=True, timeout=30, env=environment, check=True)
        require(json.loads(result.stdout)['status'] == 'CPU_runner_preflight_pass', 'Actual collector preflight failed')
        return report
    runtime.admission = globals_['admission'] = admission
    return runtime


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-preflight']:
        with redirect_stdout(sys.stderr):
            report = cpu_preflight(json.load(sys.stdin))
        print(json.dumps(report))
    else:
        prepared().main()
