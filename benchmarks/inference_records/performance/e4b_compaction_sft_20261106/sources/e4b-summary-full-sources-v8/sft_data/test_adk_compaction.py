"""Target masks and context limits independent of GPU and external traces."""
from pathlib import Path
import asyncio
import gzip
import json
import os
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_adk_compaction import render_target, template_messages, replay, valid_summary, SummaryClient
from build_multiteacher import fenced_messages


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
    text='Changed parser.py; focused test passes; integration test remains.'
    assert valid_summary(choice(text)) == text
    with pytest.raises(ValueError,match='instead of compacting'):
        valid_summary(choice('Please paste the full dialogue history, and I will summarize it.'))
    with pytest.raises(ValueError,match='naturally'):
        valid_summary(choice(text,'length'))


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
        return httpx.Response(200,json=dict(choices=[dict(finish_reason='stop',message=dict(content='Progress retained.'))],
                                           usage=dict(prompt_tokens=50,completion_tokens=4)))
    async def run():
        client=SummaryClient('http://fixture','e4b',log,True)
        await client.http.aclose()
        client.http=httpx.AsyncClient(base_url='http://fixture',transport=httpx.MockTransport(respond))
        try:
            text,_=await client([dict(role='user',content='Summarize fixture.')])
            assert text=='Progress retained.'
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
    episode = dict(source=dict(record_id='synthetic-compaction-fixture'),axes=dict(family='general_repair'),
        messages=[dict(role='system',content='Use native tools.'),dict(role='user',content='Repair a synthetic regression.')])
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
    if not narration:
        copied=[r for r in rows if r.get('summary_target_method')=='unchanged_previous_summary']
        assert copied and all(r['teacher_usage'] is None for r in copied)
