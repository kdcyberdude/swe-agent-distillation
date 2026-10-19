"""Synthetic native-compaction selection witness; never calls a model or tool."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
COMPACTION_SHA = 'a80fbd53ecc372c3811ed79533dff031ddbc3402447bfdfc212c73b8f36d8682'
CONTENTS_SHA = 'f0441e4903e0f9f41cd99b6f8fdbfdac9843923dabc1d998e19112d20d2ce6fa'


async def inside(output):
    from types import SimpleNamespace
    from google.genai import types
    from google.adk.apps import compaction
    from google.adk.events.event import Event
    from google.adk.events.event_actions import EventActions, EventCompaction
    from google.adk.flows.llm_flows import contents
    from google.adk.sessions.session import Session

    assert hashlib.sha256(Path(compaction.__file__).read_bytes()).hexdigest() == COMPACTION_SHA
    assert hashlib.sha256(Path(contents.__file__).read_bytes()).hexdigest() == CONTENTS_SHA

    def events():
        bodies = [
            types.Content(role='user', parts=[types.Part(text='synthetic old user')]),
            types.Content(role='model', parts=[types.Part(text='synthetic old answer')]),
            types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(
                id='A', name='bash', args={'command': 'a' * 70000}))]),
            types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(
                id='A', name='bash', response={'result': 'synthetic complete'}))]),
            types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(
                id='B', name='bash', args={'command': 'b' * 50000}))]),
            types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(
                id='B', name='bash', response={'result': 'synthetic complete'}))]),
            types.Content(role='user', parts=[types.Part(text='synthetic next turn')]),
        ]
        result = [Event(id=f'e{i}', timestamp=float(i + 1), invocation_id='synthetic',
            author='actor' if body.role == 'model' else 'user', content=body)
            for i, body in enumerate(bodies)]
        result[4].usage_metadata = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=20385, candidates_token_count=12127, total_token_count=32512)
        return result

    class SyntheticSummary:
        async def maybe_summarize_events(self, *, events):
            return Event(author='model', timestamp=8., actions=EventActions(compaction=EventCompaction(
                start_timestamp=events[0].timestamp, end_timestamp=events[-1].timestamp,
                compacted_content=types.Content(role='user', parts=[types.Part(text='synthetic summary')]))))

    class AppendOnly:
        async def append_event(self, *, session, event):
            session.events.append(event)
            return event

    rows = []
    for label, threshold, retention, pending in [
        *[(f'threshold_{value}', value, 5, False) for value in (14000, 13000, 12000, 11000, 1000)],
        ('retention3_selection_only', 13000, 3, False),
        ('pending_call_protection', 13000, 0, True),
    ]:
        raw = events()[:5] if pending else events()
        before = [e.model_dump(mode='json') for e in raw]
        session = Session(id=label, app_name='synthetic', user_id='synthetic', events=raw)
        config = SimpleNamespace(token_threshold=threshold, event_retention_size=retention,
            summarizer=SyntheticSummary(), compaction_interval=15, overlap_size=2)
        changed = await compaction._run_compaction_for_token_threshold_config(
            config=config, session=session, session_service=AppendOnly(), agent=SimpleNamespace(name='actor'))
        assert changed and [e.model_dump(mode='json') for e in session.events[:len(raw)]] == before
        assembled = contents._process_compaction_events(session.events)
        retained = [e.id for e in assembled if e.id in {r.id for r in raw}]
        commands = [p.function_call for e in assembled if e.content for p in e.content.parts or []
                    if p.function_call]
        command_ids = [c.id for c in commands]
        command_chars = sum(len(c.args.get('command', '')) for c in commands)
        if label.startswith('threshold_'):
            assert command_ids == ['A', 'B'] and command_chars == 120000
        else:
            assert command_ids == ['B'] and command_chars == 50000
        rows.append(dict(case=label, threshold=threshold, retained_events=retention,
            retained_ids=retained, retained_command_ids=command_ids, retained_command_chars=command_chars,
            original_events_unchanged=True))
    result = dict(passed=True, cases=rows, compaction_sha256=COMPACTION_SHA, contents_sha256=CONTENTS_SHA,
        scope='Synthetic events and a fixed fake summary exercise actual pinned native selection and '
              'assembly. All five threshold values retain both large completed tool calls with retention5. '
              'Retention3 is a selection-only comparison, not enabled policy or a token-fit/quality proof. '
              'Pending tool calls and raw session events stay intact. Repeated-letter fixtures are not '
              '32K token workloads; no model, tool, private payload, numerical, performance or quality call.')
    (output / 'witness.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.inside:
        import asyncio
        asyncio.run(inside(args.output))
    else:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        assert args.output.resolve().is_relative_to('/alex/gemma_swe_artifacts')
        args.output.mkdir(parents=True)
        name = f'e2b-compaction-tail-{os.getpid()}'
        command = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
            '--network=none', '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
            '--cpus=1', '--memory=1g', '--pids-limit=64',
            '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
            '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
            '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'OTEL_SDK_DISABLED=true',
            '--mount', f'type=bind,src={Path(__file__).resolve()},dst=/witness.py,readonly',
            '--mount', f'type=bind,src={args.output.resolve()},dst=/output',
            '--entrypoint=/opt/adk/bin/python', IMAGE, '-B', '/witness.py', '--inside', '--output', '/output']
        (args.output / 'launch.json').write_text(json.dumps(dict(command=command), indent=2) + '\n')
        try:
            with (args.output / 'witness.log').open('x') as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=90)
        finally:
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
        print((args.output / 'witness.json').read_text())
