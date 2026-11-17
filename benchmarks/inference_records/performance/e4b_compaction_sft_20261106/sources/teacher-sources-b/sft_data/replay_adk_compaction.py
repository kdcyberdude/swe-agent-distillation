"""Causally replay admitted external actions through the pinned ADK compactor.

Recorded tools are observations, never executable commands. Only summary calls
use inference. Original success labels do not certify the new conditioning.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from prepare_windows import chosen_assistant_indexes

SERIALIZATION = 'adk-compaction-native-v3'
CONTEXT = 32768


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def render_target(tokenizer, messages, target, tools):
    """Align assistant-only labels with the actual inference generation prefix."""
    kwargs = dict(enable_thinking=True)
    if tools:
        kwargs['tools'] = tools
    marker = 'SFT_TARGET_' + digest([messages, target])
    dummy = tokenizer.apply_chat_template(messages + [dict(role='assistant', content=marker)],
                                          tokenize=False, add_generation_prompt=False, **kwargs)
    if dummy.count(marker) != 1:
        raise ValueError('ambiguous target boundary')
    before = dummy[:dummy.index(marker)]
    full = tokenizer.apply_chat_template(messages + [target], tokenize=False,
                                         add_generation_prompt=False, **kwargs)
    if not full.startswith(before):
        raise ValueError('target boundary is not a template prefix')
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    continuation = full[len(before):]
    if prefix.endswith('<|channel>thought\n'):
        continuation = '<channel|>' + continuation
    text = prefix + continuation
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    prefix_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    if ids[:len(prefix_ids)] != prefix_ids or len(ids) <= len(prefix_ids):
        raise ValueError('token boundary mismatch')
    if len(ids) > CONTEXT:
        raise ValueError('combined context exceeds 32768; no history or target was truncated')
    return dict(input_ids=ids, loss_start=len(prefix_ids), token_count=len(ids),
                target_tokens=len(ids) - len(prefix_ids), serialization_version=SERIALIZATION,
                rendered_sha256=hashlib.sha256(text.encode()).hexdigest(),
                label_mask_sha256=digest([-100] * len(prefix_ids) + ids[len(prefix_ids):]))


def plain(value):
    return json.loads(json.dumps(value, default=lambda x: x.model_dump(exclude_none=True)))


def template_messages(messages):
    """vLLM deserializes OpenAI argument strings before applying Gemma's template."""
    result = plain(messages)
    for message in result:
        for call in message.get('tool_calls') or []:
            function = call['function']
            if isinstance(function['arguments'], str):
                function['arguments'] = json.loads(function['arguments'])
            if not isinstance(function['arguments'], dict):
                raise ValueError('tool arguments must be an object')
    return result


class SummaryClient:
    def __init__(self, url, model):
        import httpx
        self.http = httpx.AsyncClient(base_url=url, timeout=600, trust_env=False)
        self.model = model

    async def __call__(self, messages):
        response = await self.http.post('/v1/chat/completions', json=dict(
            model=self.model, messages=messages, max_tokens=CONTEXT, temperature=0.2, seed=7,
            chat_template_kwargs=dict(enable_thinking=True)))
        response.raise_for_status()
        payload = response.json()
        choice = payload['choices'][0]
        if choice['finish_reason'] != 'stop' or not choice['message'].get('content', '').strip():
            raise ValueError('summary did not complete naturally')
        return choice['message']['content'], payload['usage']


async def replay(episode, tools, tokenizer, summarize, output):
    """Use an actual Runner/App; its event selection and summary prompt are unmodified."""
    from google.adk.agents import LlmAgent
    from google.adk.apps.app import App, EventsCompactionConfig
    from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.lite_llm import _get_completion_inputs
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.adk.tools.base_tool import BaseTool
    from google.genai import types
    from pydantic import PrivateAttr

    actions = [(i, m) for i, m in enumerate(episode['messages']) if m['role'] == 'assistant']
    selected = set(chosen_assistant_indexes(episode['messages'], 8))
    state = dict(position=0, summaries=0, windows=0, last_saved_summary=-1)
    evidence = gzip.open(output, 'xt')

    class RecordedTool(BaseTool):
        def __init__(self, declaration):
            self.declaration = declaration['function']
            super().__init__(name=self.declaration['name'], description=self.declaration['description'])

        def _get_declaration(self):
            return types.FunctionDeclaration(name=self.name, description=self.description,
                                             parameters_json_schema=self.declaration.get('parameters', {}))

        async def run_async(self, *, args, tool_context):
            index, action = actions[state['position'] - 1]
            call = action['tool_calls'][0]['function']
            if self.name != call['name'] or args != call['arguments']:
                raise ValueError('replay tool/action mismatch')
            if self.name == 'submit_patch':
                tool_context.actions.escalate = True
                return dict(status='historical_submission_not_reexecuted')
            observation = episode['messages'][index + 1]
            if observation['role'] != 'tool':
                raise ValueError('missing historical observation')
            try:
                return json.loads(observation['content'])
            except json.JSONDecodeError:
                return observation['content']

    class ReplayModel(BaseLlm):
        _state: dict = PrivateAttr(default_factory=dict)

        async def generate_content_async(self, llm_request, stream=False):
            if state['position'] == len(actions):
                # A recorded submit has no next teacher action. End the fixture
                # flow without inventing another supervised response or summary.
                yield LlmResponse(content=types.Content(role='model', parts=[
                    types.Part(text='Historical replay ended.')]))
                return
            messages, request_tools, _, _ = await _get_completion_inputs(llm_request, self.model)
            messages, request_tools = template_messages(messages), plain(request_tools)
            prefix_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=True, **({'tools': request_tools} if request_tools else {}))
            prefix = tokenizer(prefix_text, add_special_tokens=False)['input_ids']
            if len(prefix) >= CONTEXT:
                raise ValueError('input exceeds context; no silent truncation')
            summary = (not request_tools and len(messages) == 1 and messages[0]['role'] == 'user'
                       and messages[0]['content'].startswith(LlmEventSummarizer._DEFAULT_PROMPT_TEMPLATE.split('{')[0]))
            if summary:
                text, usage = await summarize(messages)
                target = dict(role='assistant', content=text)
                row = render_target(tokenizer, messages, target, None)
                state['summaries'] += 1
                row.update(kind='summary', source_prefix_action_count=state['position'],
                           summary_number=state['summaries'], teacher_usage=usage)
                content = types.Content(role='model', parts=[types.Part(text=text)])
            else:
                if state['position'] >= len(actions):
                    raise ValueError('runner requested an extra historical action')
                index, target = actions[state['position']]
                row = render_target(tokenizer, messages, target, request_tools)
                state['position'] += 1
                parts = [types.Part(text=target['content'])] if target['content'] else []
                for call in target['tool_calls']:
                    parts.append(types.Part(function_call=types.FunctionCall(
                        id=call['id'], name=call['function']['name'], args=call['function']['arguments'])))
                content = types.Content(role='model', parts=parts)
                row.update(kind='action', target_turn_index=index, summary_number=state['summaries'])
            row.update(source=episode['source'], axes=episode['axes'], messages=messages, target=target,
                       tools=request_tools, history_messages_dropped=0,
                       conditioning_verification='synthetic_compaction_not_locally_replayed')
            if summary or index in selected or state['last_saved_summary'] != state['summaries']:
                evidence.write(json.dumps(row, ensure_ascii=False) + '\n')
                evidence.flush()
                state['windows'] += 1
                if not summary:
                    state['last_saved_summary'] = state['summaries']
            yield LlmResponse(content=content, usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=len(prefix), candidates_token_count=row['target_tokens'],
                total_token_count=row['token_count']))

    agent = LlmAgent(name='mini_swe', model=ReplayModel(model='openai/replay'),
                     instruction=episode['messages'][0]['content'],
                     tools=[RecordedTool(t) for t in tools],
                     generate_content_config=types.GenerateContentConfig(max_output_tokens=CONTEXT))
    app = App(name='compaction_distillation', root_agent=agent, events_compaction_config=EventsCompactionConfig(
        compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5))
    service = InMemorySessionService()
    session = await service.create_session(app_name=app.name, user_id='external')
    runner = Runner(app=app, session_service=service)
    try:
        async for _ in runner.run_async(user_id='external', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text=episode['messages'][1]['content'])])):
            pass
        if state['position'] != len(actions):
            raise ValueError('runner ended before all historical actions')
        return dict(status='complete', actions=state['position'], summaries=state['summaries'],
                    windows=state['windows'], episode_sha256=digest(episode), output=str(output))
    finally:
        evidence.close()
        retained = await service.get_session(app_name=app.name, user_id='external', session_id=session.id)
        with gzip.open(str(output) + '.events.json.gz', 'xt') as stream:
            json.dump([e.model_dump(mode='json', exclude_none=True) for e in retained.events], stream)
        await runner.close()


async def run(args):
    from admission import protected_index, rejection_reason
    from transformers import AutoTokenizer
    protected = protected_index((json.loads(line) for line in
        (args.repository_root / 'data/tasks.jsonl').open() if line.strip()),
        json.loads((args.repository_root / 'benchmarks/task_ids.json').read_text()))
    if len(protected['ids']) != 129:
        raise ValueError('expected canonical 129-task exclusion set')
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tools = json.loads(args.tools.read_text())
    client = SummaryClient(args.url, args.model)
    semaphore = asyncio.Semaphore(args.concurrency)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(arguments={k: str(v) for k, v in vars(args).items()},
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    tools_sha256=hashlib.sha256(args.tools.read_bytes()).hexdigest(),
                    corpus_sha256={s: hashlib.sha256((args.corpus / (s + '.jsonl')).read_bytes()).hexdigest()
                                   for s in ('train', 'validation')},
                    serialization_version=SERIALIZATION,
                    compaction=dict(token_threshold=14336, interval=15, overlap=2, retention=5))
    lock = args.output / 'manifest.json'
    if lock.exists() and json.loads(lock.read_text()) != manifest:
        raise ValueError('replay configuration changed; use a new output directory')
    lock.write_text(json.dumps(manifest, indent=2) + '\n')
    counts = Counter()

    async def one(episode, split):
        key = digest(episode)
        directory = args.output / split
        directory.mkdir(exist_ok=True)
        receipt = directory / (key + '.json')
        reason = rejection_reason(episode, protected)
        if reason:
            raise ValueError('holdout gate: ' + reason)
        if receipt.exists():
            counts['resumed_' + json.loads(receipt.read_text())['status']] += 1
            return
        if (directory / (key + '.jsonl.gz')).exists():
            raise ValueError('interrupted evidence exists without receipt; retain it and use a new output directory')
        async with semaphore:
            try:
                result = await replay(episode, tools, tokenizer, client, directory / (key + '.jsonl.gz'))
            except Exception as error:
                result = dict(status='quarantined', error=f'{type(error).__name__}: {error}', episode_sha256=key)
            receipt.write_text(json.dumps(result, indent=2) + '\n')
            counts[result['status']] += 1
            counts['summaries'] += result.get('summaries', 0)
            if sum(counts[k] for k in ('complete', 'quarantined')) % 10 == 0:
                print(json.dumps(dict(counts)), flush=True)

    try:
        pending = []
        for split in ('train', 'validation'):
            with (args.corpus / (split + '.jsonl')).open() as stream:
                for i, line in enumerate(stream):
                    if args.limit and i >= args.limit:
                        break
                    pending.append(one(json.loads(line), split))
        await asyncio.gather(*pending)
    finally:
        await client.http.aclose()
    (args.output / 'report.json').write_text(json.dumps(dict(counts), indent=2) + '\n')
    print(json.dumps(dict(counts)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'tokenizer', 'tools', 'output', 'repository-root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--model', required=True)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.concurrency <= 0 or args.limit < 0:
        parser.error('invalid concurrency or limit')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
