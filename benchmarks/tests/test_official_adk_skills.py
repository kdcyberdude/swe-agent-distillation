"""Check task separation, canonical IDs and real ADK skill loading without a GPU."""
import asyncio
import copy
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1] / 'official_adk'
sys.path.insert(0, str(HERE))
from skill_accuracy import MODEL, SKILLS, compare, make_split, prepare, readout, skill_calls
from single_gpu import select_tasks


def test_split_preserves_canonical_numbers_and_ignores_answers():
    tasks = [dict(instance_id=f'rich_{i}', repo='Textualize/rich',
                  problem_statement='Fix table wrapping', patch=f'private answer {i}') for i in range(9)]
    canonical = ['historical_unselected'] + [task['instance_id'] for task in tasks]
    split = make_split(tasks, canonical)
    changed = copy.deepcopy(tasks)
    for task in changed:
        task.update(patch='different answer', test_patch='private test', resolved=True)
    assert make_split(changed, canonical) == split
    assert [row['number'] for row in split['tasks']] == list(range(2, 11))
    development = {row['number'] for row in split['tasks'] if row['partition'] == 'development'}
    holdout = {row['number'] for row in split['tasks'] if row['partition'] == 'holdout'}
    assert len(development) == 6 and len(holdout) == 3
    assert development.isdisjoint(holdout)
    assert 'private answer' not in json.dumps(split)


@pytest.mark.parametrize('numbers', [[], [True], [1.0], [21, 21], [99], '21'])
def test_selection_rejects_ambiguous_or_unknown_numbers(numbers):
    with pytest.raises(ValueError):
        select_tasks([dict(number=21, instance_id='fastapi_5077')], numbers)


def test_selection_keeps_published_order_and_ids():
    cohort = [dict(number=n, instance_id=f'task_{n}') for n in (21, 6, 98)]
    assert select_tasks(cohort, [98, 21]) == [cohort[0], cohort[2]]


def test_comparison_reports_paired_regressions():
    reference = dict(cases={'21': True, '98': False}, resolved=1, resolved_percent=50)
    candidate = dict(cases={'21': False, '98': True}, resolved=1, resolved_percent=50)
    result = compare(reference, candidate)
    assert result['gained_task_numbers'] == [98] and result['lost_task_numbers'] == [21]
    assert result['difference_percentage_points'] == 0
    with pytest.raises(ValueError):
        compare(reference, candidate | dict(cases={'1': True}))


def test_subset_exposes_only_available_skill_names(tmp_path):
    source = prepare(tmp_path/'api-only', 'skills', skill_names=['api-schema'])
    prompt = (source/'prompts/system.md').read_text()
    assert '- api-schema:' in prompt and '- http-client:' not in prompt
    assert [path.name for path in (source/'skills').iterdir()] == ['api-schema']
    assert json.loads((source/'candidate.json').read_text())['skills'] == ['api-schema']


def test_readout_keeps_raw_score_and_excludes_nondiscriminating_tasks(tmp_path, monkeypatch):
    import single_gpu_readout
    split = dict(tasks=[dict(number=n, instance_id=f'task_{n}', category='api-schema',
                             partition='development') for n in (21, 98, 99)])
    (tmp_path/'cohort.json').write_text(json.dumps(split['tasks']))
    model = tmp_path/MODEL
    model.mkdir()
    rows = []
    for n in (21, 98, 99):
        episode = model/'episodes'/f'task_{n}'
        episode.mkdir(parents=True)
        (episode/'events.jsonl').write_text('')
        rows.append(dict(instance_id=f'task_{n}', verification=dict(resolved=n!=98,
                         pytest_exit_code=0 if n!=98 else 1), elapsed_seconds=1))
    (model/'progress.jsonl').write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
    monkeypatch.setattr(single_gpu_readout, 'readout', lambda *a: dict(
        resolved=2,graded=3,isolated_tasks=3,max_served_combined_context=100))
    result = readout(tmp_path, split, 'development', scoring_mask=dict(eligible_task_numbers=[21, 98]))
    assert result['resolved'] == 2 and result['resolve_rate'] == 2/3
    assert result['regression_resolved'] == 1 and result['regression_resolve_rate'] == .5
    assert set(result['cases']) == {'21', '98'} and set(result['raw_cases']) == {'21', '98', '99'}
    assert result['scoring_qualified']
    with pytest.raises(ValueError):
        readout(tmp_path, split, 'holdout')


def test_episode_retention_follows_explicit_records_root(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import single_gpu
    calls = []
    retained = SimpleNamespace(RECORDS=tmp_path/'wrong')
    def retain_episode(path):
        calls.append(retained.RECORDS)
        return None
    retained.retain_episode = retain_episode
    monkeypatch.setitem(sys.modules, 'retain_inference', retained)
    monkeypatch.setattr(single_gpu, 'ROOT', tmp_path/'different-data-checkout')
    monkeypatch.setattr(single_gpu, 'SOURCE', tmp_path/'sources')
    monkeypatch.setattr(single_gpu, 'RECORDS', tmp_path/'correct-records'/'campaign')
    monkeypatch.setattr(single_gpu.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0))
    directory = tmp_path/'run'
    (directory/'episodes').mkdir(parents=True)
    (directory/'server_config.json').write_text('{}')
    row = single_gpu.episode(directory, 'fixture', dict(instance_id='fixture',number=21))
    assert row['status'] == 'infrastructure_error'
    assert calls == [tmp_path/'correct-records']


def test_native_skill_submission_compiles_and_loads(tmp_path, monkeypatch):
    pytest.importorskip('adk_submission')
    from adk_submission import ModelRegistry, compile_submission, validate_directory
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from swegemma.config import build_submission_limits

    source = prepare(tmp_path/'submission', 'skills')
    limits, constraints = build_submission_limits()
    validate_directory(source, limits=limits)
    models = ModelRegistry()
    models.register(MODEL, LiteLlm(model='openai/' + MODEL, api_key='EMPTY'))
    actions = []
    def run_command(command: str) -> str:
        """Run a fixture command."""
        actions.append(command)
        return 'fixture result'
    def submit_patch() -> str:
        """Submit a fixture patch."""
        actions.append('submit_patch')
        return 'fixture submitted'
    def read_file(filepath: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read a bounded fixture file."""
        return 'fixture source'
    def edit_file(filepath: str, old_string: str, new_string: str) -> str:
        """Apply an exact fixture edit."""
        return 'fixture edited'
    def write_file(filepath: str, content: str) -> str:
        """Create a fixture file."""
        return 'fixture written'
    def get_status() -> str:
        """Read fixture budget."""
        return 'fixture budget'
    agent = compile_submission(source, dict(run_command=run_command, submit_patch=submit_patch,
        read_file=read_file, edit_file=edit_file, write_file=write_file, get_status=get_status),
                               models, limits=limits, generation_constraints=constraints)
    assert not agent.sub_agents
    assert agent.generate_content_config.max_output_tokens == 8192
    assert agent.generate_content_config.thinking_config.thinking_budget == 4096
    assert len(list((source/'skills').glob('*/SKILL.md'))) == len(SKILLS)
    turns = []
    async def policy(self, llm_request, *args, **kwargs):
        turns.append(llm_request)
        if len(turns) == 1:
            part = types.Part(function_call=types.FunctionCall(name='load_skill', args={'skill_name': 'api-schema'}))
        elif len(turns) == 2:
            assert 'Trace the value through the actual pipeline' in str(llm_request.contents)
            part = types.Part(function_call=types.FunctionCall(name='run_command', args={'command': 'fixture'}))
        elif len(turns) == 3:
            part = types.Part(function_call=types.FunctionCall(name='submit_patch', args={}))
        else:
            part = types.Part(text='Completed fixture.')
        yield LlmResponse(content=types.Content(role='model', parts=[part]))
    monkeypatch.setattr(LiteLlm, 'generate_content_async', policy)
    async def run():
        sessions = InMemorySessionService()
        await sessions.create_session(app_name='fixture', user_id='fixture', session_id='fixture')
        runner = Runner(app_name='fixture', agent=agent, session_service=sessions)
        return [event async for event in runner.run_async(user_id='fixture', session_id='fixture',
            new_message=types.Content(role='user', parts=[types.Part(text='Repair a validation bug.')]))]
    events = asyncio.run(run())
    calls = [name for event in events for name in skill_calls(event.model_dump(mode='json'))]
    assert calls == ['api-schema']
    assert actions == ['fixture', 'submit_patch']
    assert events[-1].is_final_response()
