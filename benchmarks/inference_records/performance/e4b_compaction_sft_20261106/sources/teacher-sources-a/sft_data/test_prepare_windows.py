"""Window rendering must match inference and preserve complete histories."""
from pathlib import Path

import pytest

from prepare_windows import make_window


class Tokenizer:
    def __init__(self):
        self.options = []

    def apply_chat_template(self, messages, **kwargs):
        self.options.append(kwargs)
        return ''.join('[' + m['role'] + ']' + m['content'] for m in messages)

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(character) for character in text]}


def episode():
    return {'source': {'record_id': 'fixture'}, 'axes': {}, 'messages': [
        {'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'task'},
        {'role': 'assistant', 'content': 'a' * 200}, {'role': 'tool', 'content': 'b' * 200},
        {'role': 'assistant', 'content': 'fix'}]}


def test_complete_prefix_mode_never_silently_drops_actions():
    row = episode()
    assert make_window(Tokenizer(), row, 4, 100) is not None
    assert make_window(Tokenizer(), row, 4, 100, allow_history_drop=False) is None


def test_template_options_apply_to_both_target_and_mask_boundary():
    tokenizer = Tokenizer()
    options = {'tools': [{'type': 'function'}], 'enable_thinking': True}
    result = make_window(tokenizer, episode(), 4, 1000, template_kwargs=options)
    assert result['target_tokens'] == len('fix')
    assert all(call.get('tools') == options['tools'] and call.get('enable_thinking') is True
               for call in tokenizer.options)


MODEL = Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct')


@pytest.mark.skipif(not (MODEL / 'chat_template.jinja').is_file(), reason='local E4B tokenizer unavailable')
@pytest.mark.parametrize('commentary', ['', 'I will inspect the repository.'])
def test_real_gemma_tool_targets_follow_the_exact_inference_prefix(commentary):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    fixture = {'source': {'record_id': 'native-prefix-fixture'}, 'axes': {}, 'messages': [
        {'role': 'system', 'content': 'Use available tools.'},
        {'role': 'user', 'content': 'Task-free serialization fixture.'},
        {'role': 'assistant', 'content': commentary, 'tool_calls': [
            {'id': 'first', 'type': 'function', 'function': {'name': 'run_command', 'arguments': {'command': 'true'}}}]},
        {'role': 'tool', 'tool_call_id': 'first', 'content': 'OBSERVATION_FIXTURE'},
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'second', 'type': 'function', 'function': {'name': 'submit_patch', 'arguments': {}}}]}]}
    options = {'enable_thinking': True, 'tools': [
        {'type': 'function', 'function': {'name': name, 'parameters': {'type': 'object'}}}
        for name in ['run_command', 'submit_patch']]}
    for index, name in [(2, 'run_command'), (4, 'submit_patch')]:
        window = make_window(tokenizer, fixture, index, 32768, template_kwargs=options,
                             allow_history_drop=False, align_inference_prefix=True)
        assert window is not None
        prefix = tokenizer.apply_chat_template(fixture['messages'][:index], tokenize=False,
                                               add_generation_prompt=True, **options)
        prefix_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
        ids = tokenizer(window['rendered_text'], add_special_tokens=False)['input_ids']
        assert ids[:window['loss_start']] == prefix_ids
        target = tokenizer.decode(ids[window['loss_start']:], skip_special_tokens=False)
        assert 'call:' + name in target and 'OBSERVATION_FIXTURE' not in target
        if prefix.endswith('<|channel>thought\n'):
            assert target.startswith('<channel|><|tool_call>')
        assert make_window(tokenizer, fixture, index, len(ids) - 1, template_kwargs=options,
                           allow_history_drop=False, align_inference_prefix=True) is None
