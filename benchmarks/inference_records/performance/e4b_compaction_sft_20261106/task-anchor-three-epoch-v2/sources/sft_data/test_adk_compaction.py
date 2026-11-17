"""Target masks and context limits independent of GPU and external traces."""
from pathlib import Path
import asyncio
import gzip
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_adk_compaction import render_target, template_messages, replay, valid_summary, SummaryClient
from build_multiteacher import fenced_messages


@pytest.fixture
def protected_repository(tmp_path):
    tasks=[dict(instance_id='protected_'+str(2000+i),repo='owner/protected',base_commit='a'*40,
                problem_statement='Protected issue '+str(i)) for i in range(129)]
    (tmp_path/'data').mkdir();(tmp_path/'benchmarks').mkdir()
    (tmp_path/'data/tasks.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in tasks))
    (tmp_path/'benchmarks/task_ids.json').write_text(json.dumps([t['instance_id'] for t in tasks]))
    return tmp_path


def test_builder_entrypoint_excludes_other_tasks_from_protected_repositories(protected_repository,monkeypatch):
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq
    import build_multiteacher
    root=protected_repository;downloads=root/'downloads';downloads.mkdir()
    records=[]
    for i,repo in enumerate(['fork/protected']+['outside/project-'+str(i) for i in range(20)]):
        messages=[dict(role='system',content='Source harness'),dict(role='user',content='Fix a unique fixture '+str(i)),
                  dict(role='assistant',content='',tool_calls=[dict(id='submit',type='function',function=dict(
                      name='bash',arguments=json.dumps(dict(command='echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'))))])]
        records.append(dict(repo=repo,instance_id=repo.replace('/','_')+'_pr9999',trajectory_id='record-'+str(i),
            language='python',license='MIT',resolved=1,messages=messages,metadata=dict(
                teacher_model=dict(name='Qwen3.8-27B',reasoning_effort='xhigh'),reference_patch=dict(patch='FORBIDDEN_REFERENCE'))))
    path=downloads/'fixture.parquet';pq.write_table(pa.Table.from_pylist(records),path)
    manifest=root/'manifest.json';manifest.write_text(json.dumps([dict(dataset_id='nvidia/Open-SWE-Traces',revision='b'*40,
        path='fixture.parquet',local_name=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),protocol='nvidia-mini-bash')]))
    prompt=root/'system.md';prompt.write_text('Repair using native tools.')
    output=root/'corpus'
    monkeypatch.setattr(sys,'argv',['builder','--manifest',str(manifest),'--downloads',str(downloads),
        '--repository-root',str(root),'--system-prompt',str(prompt),'--output',str(output)])
    build_multiteacher.main()
    rows=[json.loads(line) for split in ('train','validation') for line in (output/(split+'.jsonl')).open()]
    assert len(rows)==20 and all(r['source']['repo'].startswith('outside/') for r in rows)
    assert 'FORBIDDEN_REFERENCE' not in json.dumps(rows)
    report=json.loads((output/'report.json').read_text())
    assert report['rejected']['admission:eval_repository']==1


def test_replay_rejects_entire_contaminated_cohort_before_any_model_call(protected_repository,monkeypatch):
    import replay_adk_compaction as compaction
    from transformers import AutoTokenizer
    root=protected_repository;corpus=root/'corpus';corpus.mkdir();tokenizer=root/'tokenizer';tokenizer.mkdir()
    for name in ('config.json','tokenizer_config.json','tokenizer.json','chat_template.jinja'):(tokenizer/name).write_text('{}')
    def episode(repo):
        return dict(source=dict(dataset_id='example/trace',revision='b'*40,record_id=repo,repo=repo,
            task_text='A distinct external issue',instance_id='distinct_9999'),messages=[dict(role='user',content='Fix fixture')])
    (corpus/'train.jsonl').write_text(''.join(json.dumps(episode(repo))+'\n' for repo in ('outside/valid','fork/protected')))
    (corpus/'validation.jsonl').write_text('')
    tools=root/'tools.json';tools.write_text('[]')
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *a,**kw:CharacterTokenizer())
    calls=[]
    async def forbidden(*args,**kwargs):
        calls.append(True)
        raise AssertionError('Invalid cohort must fail before model replay')
    monkeypatch.setattr(compaction,'replay',forbidden)
    args=SimpleNamespace(repository_root=root,tokenizer=tokenizer,tools=tools,corpus=corpus,output=root/'replay',
        model='gemma-4-e4b-it-qat-w4a16-ct',url='http://fixture',concurrency=2,summary_thinking=True,limit=0,shard_count=1,shard_index=0)
    with pytest.raises(ValueError,match='holdout gate: eval_repository'):
        asyncio.run(compaction.run(args))
    assert not calls


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, **kwargs):
        text = ''.join(m['role'] + ':' + m['content'] + '\n' for m in messages)
        if add_generation_prompt:
            text += 'assistant:'
        return self(text)['input_ids'] if tokenize else text

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text]}


def test_summary_rejects_missing_history_requests_and_truncation():
    def choice(text, reason='stop'):
        return dict(message=dict(content=text),finish_reason=reason)
    text='Changed parser.py; focused test passes.\nPending action: Run the integration test.'
    assert valid_summary(choice(text)) == text
    with pytest.raises(ValueError,match='instead of compacting'):
        valid_summary(choice('Please paste the full dialogue history, and I will summarize it.'))
    with pytest.raises(ValueError,match='naturally'):
        valid_summary(choice(text,'length'))


def test_summary_rejects_premature_agent_submission():
    def choice(text):return dict(message=dict(content=text),finish_reason='stop')
    with pytest.raises(ValueError,match='before submit_patch'):
        valid_summary(choice('The agent created the patch file and submitted it. No pending work remains.'))
    assert valid_summary(choice('The patch has not yet been submitted.\nPending action: Verify and submit the patch.'))
    assert valid_summary(choice('The client submitted an HTTP request.\nPending action: Investigate the response.'))


@pytest.mark.parametrize('text',[
    'The agent plans to verify the CLI. No pending work remains.',
    '**Pending action:** None. Investigation is concluded.',
    'Pending action: Done.',
])
def test_summary_requires_an_active_pending_handoff(text):
    with pytest.raises(ValueError,match='Pending action|pending work'):
        valid_summary(dict(message=dict(content=text),finish_reason='stop'))


@pytest.mark.parametrize('recovers',[True,False])
def test_summary_client_retries_invalid_targets_once_and_preserves_rejections(tmp_path,recovers):
    httpx=pytest.importorskip('httpx')
    calls=[]
    def respond(request):
        calls.append(json.loads(request.content))
        text='The agent submitted the patch.' if len(calls)==1 or not recovers else 'Pending action: Create and submit the patch.'
        return httpx.Response(200,json=dict(choices=[dict(finish_reason='stop',message=dict(content=text))],usage={}))
    async def run():
        client=SummaryClient('http://fixture','e4b',tmp_path/'calls.jsonl',True)
        await client.http.aclose()
        client.http=httpx.AsyncClient(base_url='http://fixture',transport=httpx.MockTransport(respond))
        try:
            if recovers:
                text,_=await client([dict(role='user',content='The agent plans to submit the patch.')])
                assert text=='Pending action: Create and submit the patch.'
            else:
                with pytest.raises(ValueError,match='before submit_patch'):
                    await client([dict(role='user',content='The agent plans to submit the patch.')])
        finally:await client.http.aclose()
    asyncio.run(run())
    assert len(calls)==2
    events=[json.loads(line) for line in (tmp_path/'calls.jsonl').read_text().splitlines()]
    expected=['start','finish','rejected','start','finish']
    assert [r['type'] for r in events]==expected+([] if recovers else ['rejected'])


def test_summary_client_matches_native_budget_and_retains_failed_responses(tmp_path):
    httpx=pytest.importorskip('httpx')
    log=tmp_path/'calls.jsonl'
    def respond(request):
        body=json.loads(request.content)
        assert 'max_tokens' not in body and 'temperature' not in body
        assert body['messages'][0]['role']=='system' and body['messages'][1]['role']=='user'
        assert body['thinking_token_budget']==4096 and body['chat_template_kwargs']['enable_thinking'] is True
        if len(log.read_text().splitlines())>1:
            return httpx.Response(500,text='fixture server error')
        return httpx.Response(200,json=dict(choices=[dict(finish_reason='stop',message=dict(content='Pending action: Verify the changes.'))],
                                           usage=dict(prompt_tokens=50,completion_tokens=4)))
    async def run():
        client=SummaryClient('http://fixture','e4b',log,True)
        await client.http.aclose()
        client.http=httpx.AsyncClient(base_url='http://fixture',transport=httpx.MockTransport(respond))
        try:
            text,_=await client([dict(role='user',content='Summarize fixture.')])
            assert text=='Pending action: Verify the changes.'
            with pytest.raises(httpx.HTTPStatusError):
                await client([dict(role='user',content='Summarize next fixture.')])
        finally:
            await client.http.aclose()
    asyncio.run(run())
    rows=[json.loads(line) for line in log.read_text().splitlines()]
    assert [r['type'] for r in rows]==['start','finish','start','finish']
    assert rows[-1]['status']==500 and rows[-1]['response']==dict(raw_text='fixture server error')


def test_dynamic_target_can_use_more_than_eight_thousand_tokens():
    row = render_target(CharacterTokenizer(), [{'role': 'user', 'content': 'issue'}],
                        {'role': 'assistant', 'content': 'x' * 9000}, [])
    assert row['target_tokens'] == 9001
    assert row['token_count'] <= 32768
    assert row['input_ids'][row['loss_start']:] == [ord('x')] * 9000 + [ord('\n')]


def test_oversize_pair_is_rejected_without_dropping_either_side():
    messages = [{'role': 'user', 'content': 'x' * 32000}]
    with pytest.raises(ValueError, match='no history or target was truncated'):
        render_target(CharacterTokenizer(), messages, {'role': 'assistant', 'content': 'y' * 1000}, [])
    assert len(messages[0]['content']) == 32000


def test_openai_argument_deserialization_matches_vllm_without_mutating_evidence():
    messages = [{'role':'assistant','content':'','tool_calls':[{'function':{
        'name':'run_command','arguments':'{"command":"pwd"}'}}]}]
    converted = template_messages(messages)
    assert converted[0]['tool_calls'][0]['function']['arguments'] == {'command':'pwd'}
    assert isinstance(messages[0]['tool_calls'][0]['function']['arguments'],str)


def test_fenced_protocol_preserves_observations_and_maps_only_the_known_submit_command():
    messages = [dict(role='system',content='teacher'),dict(role='user',content='issue'),
        dict(role='assistant',content='Inspect.\n```bash\npwd\n```'),
        dict(role='user',content='<returncode>1</returncode>\n<output>failed\n</output>'),
        dict(role='assistant',content='```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached\n```')]
    result = fenced_messages(messages)
    assert result[3]['role'] == 'tool' and 'failed' in result[3]['content']
    assert result[-1]['tool_calls'][0]['function']['arguments']['command'] == 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
    with pytest.raises(ValueError,match='exactly one'):
        fenced_messages(messages[:2]+[dict(role='assistant',content='```bash\npwd\n```\n```bash\nls\n```')])


@pytest.mark.parametrize('narration',[True,False])
def test_actual_adk_rolling_summaries_are_causal_and_resume_with_native_prefixes(tmp_path,narration):
    pytest.importorskip('google.adk')
    location = os.environ.get('GEMMA_E4B_TOKENIZER')
    if not location:
        pytest.skip('set GEMMA_E4B_TOKENIZER for the official ADK integration fixture')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(location,local_files_only=True)
    tools = [dict(type='function',function=dict(name='run_command',description='Run command',parameters=dict(
        type='object',properties=dict(command=dict(type='string')),required=['command']))),
        dict(type='function',function=dict(name='submit_patch',description='Submit',parameters=dict(type='object',properties={})))]
    task = 'Repair a synthetic regression. Preserve literal {unbound_symbol} in the requested output.'
    episode = dict(source=dict(record_id='synthetic-compaction-fixture',task_text=task),axes=dict(family='general_repair'),
        messages=[dict(role='system',content='Use native tools.\nOriginal task:\n{problem_description}'),
                  dict(role='user',content=task)])
    for i in range(30):
        call_id = 'call-'+str(i)
        episode['messages'].extend([dict(role='assistant',content='Observed progress at step '+str(i) if narration else '',tool_calls=[
            dict(id=call_id,type='function',function=dict(name='run_command',arguments=dict(command='echo fixture')))]),
            dict(role='tool',name='run_command',tool_call_id=call_id,
                 content=json.dumps(dict(returncode=0,output='OBSERVATION_ONLY '*1000)))])
    episode['messages'].append(dict(role='assistant',content='FUTURE_TERMINAL_NOTE',tool_calls=[
        dict(id='finish',type='function',function=dict(name='submit_patch',arguments={}))]))
    async def summary(messages):
        assert 'OBSERVATION_ONLY' not in messages[0]['content']
        assert 'FUTURE_TERMINAL_NOTE' not in messages[0]['content']
        return 'A fixture summary of the visible past; work remains.',{}
    path = tmp_path/'fixture.jsonl.gz'
    result = asyncio.run(replay(episode,tools,tokenizer,summary,path))
    rows = [json.loads(line) for line in gzip.open(path,'rt')]
    assert result['actions'] == 31 and result['summaries'] > 1
    assert all(r['token_count'] <= 32768 and r['history_messages_dropped'] == 0 for r in rows)
    assert any(r['kind']=='action' and r['summary_number']>0 for r in rows)
    latest_summary = None
    for row in rows:
        if row['kind']=='summary':
            latest_summary = row['target']['content']
            continue
        visible = tokenizer.decode(row['input_ids'][:row['loss_start']],skip_special_tokens=False)
        assert task in visible
        if row['summary_number']:
            assert latest_summary in visible
            assert 'OBSERVATION_ONLY' in visible
    if not narration:
        copied=[r for r in rows if r.get('summary_target_method')=='unchanged_previous_summary']
        assert copied and all(r['teacher_usage'] is None for r in copied)
