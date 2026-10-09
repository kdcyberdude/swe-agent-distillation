"""Private eight-step collection budget over the frozen public-task collector.

Private step and capture capacity are both eight. A parent120s hard timeout remains a failed partial;
the original runner grades real patches after normal or step-limit closure.
"""
import inspect
from pathlib import Path

from e2b_offpolicy_admission_v1 import require, sha
import e2b_offpolicy_parent_v4 as basis
from e2b_chat_capture_eight_request_resume_20261008 import binding, install_capture

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'e2b_offpolicy_parent_v4.py'
SOURCE_SHA = '39ade0a13ad9a396a0c9dbffbc1d3324e39652990fc133ed305e5b4cdd1626a6'
BUDGET = {'max_steps': 8, 'max_output_tokens': 512, 'tool_timeout_seconds': 30,
          'episode_timeout_seconds': 120, 'parent_timeout_seconds': 1200,
          'time_cap_graded_episode_guaranteed': False, 'synthetic_rewards_allowed': False}


def episode_source(code):
    replacements = (
        ('seed=seed, max_steps=2,', 'seed=seed, max_steps=8,'),
        ("'max_steps': 2, 'tool_seconds': 30", "'max_steps': 8, 'tool_seconds': 30"),
    )
    for before, after in replacements:
        require(code.count(before) == 1, 'Original public step-budget seam changed')
        code = code.replace(before, after)
    return code


def collector_source():
    require(sha(SOURCE) == SOURCE_SHA, 'Frozen combined collector changed')
    code = inspect.getsource(basis.collector_run)
    replacements = (
        ('    code = episode.module_source()\n',
         '    code = episode_source(episode.module_source())\n'),
        ("'RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, CONTEXT_SOURCE, EPISODE_SOURCE,')",
         "'RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, CONTEXT_SOURCE, EPISODE_SOURCE, STEP_BUDGET_SOURCE, CHAT_CAPTURE_SOURCE, CHAT_CAPTURE_ROUTE,')"),
        ("'EPISODE_SOURCE': EPISODE, 'bind_runner': bind_runner}",
         "'EPISODE_SOURCE': EPISODE, 'STEP_BUDGET_SOURCE': STEP_BUDGET_SOURCE, 'CHAT_CAPTURE_SOURCE': CHAT_CAPTURE_SOURCE, 'CHAT_CAPTURE_ROUTE': CHAT_CAPTURE_ROUTE, 'bind_runner': bind_runner}"),
    )
    replacements += (('    original = original_collector()\n', '    original = original_collector()\n    install_capture(original, packet, output)\n'),)
    for before, after in replacements:
        require(code.count(before) == 1, 'Original collector source-binding seam changed')
        code = code.replace(before, after)
    return code


def collector_run(packet, attempt, output):
    require(packet['rollout_budget'] == BUDGET, 'Explicit eight-step collection budget required')
    require(packet['source_sha256'].get(str(Path(__file__).resolve())) == sha(__file__),
            'Eight-step collector source is not pinned')
    namespace = dict(vars(basis))
    require(packet['chat_capture_policy'] == binding(), 'Private eight-request capture binding changed')
    route = Path(output).parent / (Path(output).name + '-capture-route.json')
    namespace.update(episode_source=episode_source, STEP_BUDGET_SOURCE=Path(__file__).resolve(),
        CHAT_CAPTURE_SOURCE=Path(binding()['module']), CHAT_CAPTURE_ROUTE=route, install_capture=install_capture)
    exec(compile(collector_source(), str(SOURCE) + ':eight-step-budget', 'exec'), namespace)
    return namespace['collector_run'](packet, attempt, output)
