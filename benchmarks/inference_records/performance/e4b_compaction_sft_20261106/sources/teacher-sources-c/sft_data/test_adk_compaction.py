"""Target masks and context limits independent of GPU and external traces."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_adk_compaction import render_target, template_messages
from build_multiteacher import fenced_messages


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, **kwargs):
        text = ''.join(m['role'] + ':' + m['content'] + '\n' for m in messages)
        if add_generation_prompt:
            text += 'assistant:'
        return self(text)['input_ids'] if tokenize else text

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text]}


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
