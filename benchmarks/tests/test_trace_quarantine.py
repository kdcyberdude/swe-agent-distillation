import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'official_adk'))
import trace_quarantine as tq


def step(command=None, output=''):
    calls = [dict(function_name='run_command', arguments=dict(command=command))] if command else []
    return dict(tool_calls=calls, observation=dict(content=output))


def test_trace_reasons_flags_only_the_task_library():
    lookup = step('grep -n append_tokens /opt/adk/lib/python3.12/site-packages/rich/text.py')
    assert tq.trace_reasons([lookup], 'rich')[0] == ['installed_library_lookup']
    assert tq.trace_reasons([lookup], 'fastapi')[0] == []  # another library is a dependency, not the answer
    assert tq.trace_reasons([step('unzip -p /wheels/rich-15.0.0-py3-none-any.whl rich/text.py')], 'rich')[0] == [
        'installed_library_lookup']
    assert tq.trace_reasons([step('cat /usr/local/lib/python3.12/dist-packages/pip/_vendor/rich/text.py')], 'rich')[0] == [
        'installed_library_lookup']
    seen = step('python -c "import requests; print(requests.__file__)"',
                '/opt/adk/lib/python3.12/site-packages/requests/__init__.py')
    assert tq.trace_reasons([seen], 'requests')[0] == ['installed_library_seen']
    clean = step('cd /workspace && python -m pytest tests/test_text.py -q', 'File "/workspace/rich/text.py", line 3')
    assert tq.trace_reasons([clean], 'rich') == ([], None)


def test_build_counts_a_task_as_solved_only_through_trusted_episodes(tmp_path):
    rows = []
    for key, steps, resolved in (('rich_1__r1', [step('cat /opt/adk/lib/python3.12/site-packages/rich/a.py')], True),
                                 ('rich_2__r1', [step('ls')], True), ('rich_2__r2', [step('ls')], False),
                                 ('rich_3__r1', [step('ls')], True), ('rich_4__r1', [step('ls')], False),
                                 ('rich_5__r1', [step('unzip /public-wheels/rich-15.0.0-py3-none-any.whl')], True),
                                 ('rich_5__r2', [step('ls')], False)):
        directory = tmp_path / key
        directory.mkdir()
        (directory / 'trajectory.json').write_text(json.dumps(dict(steps=steps)))
        rows.append(dict(episode_key=key, instance_id=key.split('__')[0], rollout=key[-1], status='complete',
                         verification=dict(resolved=resolved), retained_directory=str(directory)))
    progress = tmp_path / 'progress.jsonl'
    progress.write_text('\n'.join(map(json.dumps, rows)))
    manifest = tq.build(progress, ungradable=['rich_4'], free_pass=['rich_3'])
    assert {k: v['status'] for k, v in manifest['tasks'].items()} == dict(
        rich_1='not_validly_attempted', rich_2='solved', rich_3='free_pass', rich_4='ungradable',
        rich_5='solve_withdrawn')
    assert manifest['episodes']['rich_1__r1']['trusted'] is False
    assert manifest['summary']['raw_resolved_tasks'] == 4


def test_library_copies_finds_installed_and_vendored_copies_only(tmp_path):
    import actor_isolation
    root = tmp_path / 'site-packages'
    for package in ('rich', 'pip/_vendor/rich', 'botocore/vendored/requests', 'google/resumable_media/requests', 'fastapi'):
        (root / package).mkdir(parents=True)
        (root / package / '__init__.py').write_text('')
    (root / 'requests').mkdir()  # no __init__.py: not a package copy
    found = lambda name: [str(p.relative_to(root)) for p in actor_isolation.library_copies(name, [root])]
    assert found('rich') == ['pip/_vendor/rich', 'rich']
    assert found('requests') == ['botocore/vendored/requests']  # unrelated modules named requests stay visible
    assert actor_isolation.cloak_gid('rich') != actor_isolation.cloak_gid('fastapi')
