"""Optional integration checks using the real pinned organizer libraries, without inference."""

import asyncio
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import pytest


pytest.importorskip('swegemma')
if importlib.metadata.version('google-adk') != '1.36.1':
    pytest.skip('Requires the organizer ADK 1.36.1 wheel', allow_module_level=True)

HERE = Path(__file__).resolve().parents[1] / 'official_adk'
sys.path.insert(0, str(HERE))
from local_settings import DEFAULTS, validate
from agent_profiles import write_mini_submission

spec = importlib.util.spec_from_file_location('official_runtime', HERE / 'runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def test_gpu_drain_keeps_cpu_grading_alive_and_preserves_shutdown_log(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(runtime,'WORK',tmp_path)
    log=tmp_path/'native.log';log.write_text('inference\n')
    calls=[]
    server=SimpleNamespace(log_path=str(log),process=SimpleNamespace(poll=lambda:None))
    def stop():
        calls.append('stop')
        with log.open('a') as stream:stream.write('shutdown\n')
        log.unlink();server.process=None
    server.stop=stop
    (tmp_path/'drain-inference.json').write_text('{}')
    ticks=[]
    def tick(seconds):
        assert json.loads((tmp_path/'inference-drained.json').read_text())['server_stopped']
        ticks.append(seconds)
        if len(ticks)==2:raise SystemExit
    monkeypatch.setattr(runtime.time,'sleep',tick)
    with pytest.raises(SystemExit):runtime.wait_for_serving(server,True)
    assert calls==['stop'] and ticks==[1,1]
    assert (tmp_path/'vllm_native.log').read_text()=='inference\nshutdown\n'


def test_drain_requires_explicit_runtime_opt_in(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(runtime,'WORK',tmp_path)
    (tmp_path/'drain-inference.json').write_text('{}')
    def forbidden():raise AssertionError('Legacy runtime must not drain')
    server=SimpleNamespace(process=SimpleNamespace(poll=lambda:None),stop=forbidden)
    def stop_wait(seconds):raise SystemExit
    monkeypatch.setattr(runtime.time,'sleep',stop_wait)
    with pytest.raises(SystemExit):runtime.wait_for_serving(server,False)
    assert not (tmp_path/'inference-drained.json').exists()


@pytest.fixture
def submission(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'prompt.md').write_text('Repair the repository.')
    (source / 'sampling.yaml').write_text('temperature: 0.2\nmax_output_tokens: 16384\n')
    (source / 'agent.yaml').write_text(
        'name: repair\nmodel: gemma-4-31b-it-qat-w4a16-ct\n'
        'instruction: !include prompt.md\n'
        'tools: [run_command]\ngenerate_content_config: !include sampling.yaml\n')
    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.setattr(runtime, 'SOURCE', source)
    monkeypatch.setattr(runtime, 'WORK', work)
    monkeypatch.setattr(runtime, 'SUBMISSION', work / 'submission')
    c = validate(DEFAULTS | {'max_output_tokens': 2048, 'thinking_budget': 512, 'temperature': .1})
    c.update(builtin_submission=True, tool_call_parser='gemma4', reasoning_parser='gemma4')
    runtime.prepare_submission(c)
    return c


def test_overrides_compile_through_official_agent_and_server(submission):
    from adk_submission import compile_submission
    from google.adk.agents.run_config import RunConfig
    from swegemma.config import build_submission_limits

    server, adapters = runtime.server_objects(submission)
    command = server.build_cmd()
    assert command[command.index('--max-model-len') + 1] == '32768'
    assert command[command.index('--tensor-parallel-size') + 1] == '2'
    assert command[command.index('--pipeline-parallel-size') + 1] == '3'
    assert '--reasoning-config' in command
    server.config.host = '127.0.0.1'
    model = submission['model']
    models = server.create_model_registry(aliases={model: model}, model_prefix='openai/', api_key='EMPTY')
    limits, constraints = build_submission_limits()
    assert RunConfig(max_llm_calls=submission['max_turns']).max_llm_calls == 800
    assert limits.max_loop_iterations == 500  # Separate structural limit for LoopAgent.
    def run_command(command: str) -> str:
        """Execute a shell command."""
        raise AssertionError('Tools must not execute during this CPU check')
    agent = compile_submission(runtime.SUBMISSION, {'run_command': run_command}, models,
        limits=limits, generation_constraints=constraints, adapter_manifest=adapters)
    assert agent.generate_content_config.max_output_tokens == 2048
    assert agent.generate_content_config.thinking_config.thinking_budget == 512
    assert agent.generate_content_config.temperature == .1
    assert agent.instruction == 'Repair the repository.'
    assert (runtime.WORK / 'submission.zip').is_file()


def test_default_pi_profile_compiles_through_official_validator(tmp_path):
    from adk_submission import compile_submission, validate_directory
    from swegemma.config import build_submission_limits

    c = validate(DEFAULTS)
    c.update(tool_call_parser='gemma4', reasoning_parser='gemma4')
    source = tmp_path / 'pi'
    write_mini_submission(source, c, 'pi')
    limits, constraints = build_submission_limits()
    validate_directory(source, limits=limits)
    server, adapters = runtime.server_objects(c)
    models = server.create_model_registry(aliases={c['model']: c['model']}, model_prefix='openai/', api_key='EMPTY')
    names = ['read_file', 'run_command', 'edit_file', 'write_file', 'submit_patch']
    def tool(name):
        def call(value: str) -> str:
            """CPU fixture tool."""
            raise AssertionError('Tools must not execute during this CPU check')
        call.__name__ = name
        return call
    agent = compile_submission(source, {name: tool(name) for name in names}, models,
        limits=limits, generation_constraints=constraints, adapter_manifest=adapters)
    assert agent.name == 'pi'
    assert [t.__name__ if callable(t) else t.name for t in agent.tools] == names
    assert agent.instruction.startswith('You are a coding assistant running inside pi')


def test_separate_adk_interpreter_preserves_native_server_arguments(submission):
    stock, _ = runtime.server_objects(submission)
    separate, _ = runtime.server_objects(submission | {'native_vllm_python': '/native/python3'})
    before, after = stock.build_cmd(), separate.build_cmd()
    assert after[0] == '/native/python3' and after[1:] == before[1:]
    declared, _ = runtime.server_objects(submission | {'vllm_extra_args': ['--disable-custom-all-reduce']})
    assert declared.build_cmd() == before + ['--disable-custom-all-reduce']


def test_native_cli_preserves_server_flags_and_replica_routing(submission):
    c = submission | dict(native_vllm_python='/usr/bin/python3', data_parallel=6,
        tensor_parallel=1, pipeline_parallel=1, data_parallel_rank=4,
        vllm_extra_args=['--api-server-count', '6'])
    stock, _ = runtime.server_objects(c)
    candidate, _ = runtime.server_objects(c | dict(native_vllm_cli=True))
    before, after = stock.build_cmd(), candidate.build_cmd()
    assert before[:3] == ['/usr/bin/python3', '-m', 'vllm.entrypoints.openai.api_server']
    assert after[:4] == ['/usr/bin/python3', '-m', 'vllm.entrypoints.cli.main', 'serve']
    assert after[4:] == before[3:]
    model = candidate.create_model_registry(aliases={c['model']: c['model']},
        model_prefix='openai/').get(c['model'])
    assert model._additional_args['extra_headers'] == {'X-data-parallel-rank': '4'}


def test_qwen_xhigh_survives_real_adk_compilation_and_tool_history(tmp_path, monkeypatch):
    from adk_submission import compile_submission
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types
    import httpx
    import litellm
    from swegemma.config import build_submission_limits

    c = validate(DEFAULTS | dict(model='Qwen3.8-27B-FP8', competition_settings=False))
    c.update(tool_call_parser='qwen3_xml', reasoning_parser='qwen3')
    source = tmp_path / 'qwen'
    write_mini_submission(source, c)
    server, adapters = runtime.server_objects(c)
    models = server.create_model_registry(aliases={c['model']: c['model']}, model_prefix='openai/', api_key='EMPTY')
    limits, constraints = runtime.submission_limits(c)
    _, gemma_constraints = build_submission_limits()
    assert constraints.max_output_tokens == gemma_constraints.max_output_tokens
    def run_command(command: str) -> str:
        """Execute a shell command."""
        raise AssertionError('Fixture tools must not execute')
    def submit_patch() -> str:
        """Submit a patch."""
        raise AssertionError('Fixture tools must not execute')
    agent = compile_submission(source, dict(run_command=run_command, submit_patch=submit_patch), models,
        limits=limits, generation_constraints=constraints, adapter_manifest=adapters)
    assert agent.generate_content_config.thinking_config.thinking_budget is None
    assert agent.generate_content_config.thinking_config.include_thoughts is True
    captured = []
    async def transport(self, request, *args, **kwargs):
        assert str(request.url).endswith('/v1/chat/completions')
        captured.append(json.loads(request.content))
        return httpx.Response(200, request=request, json=dict(id='fixture', object='chat.completion',
            created=1, model=c['model'], choices=[dict(index=0, finish_reason='stop',
                message=dict(role='assistant', content='fixture'))]))
    monkeypatch.setattr(httpx.AsyncClient, 'send', transport)
    monkeypatch.setattr(litellm, 'drop_params', True)
    history = [types.Content(role='user', parts=[types.Part(text='Repair fixture.')]),
        types.Content(role='model', parts=[types.Part(text='Retained prior reasoning.', thought=True),
            types.Part(function_call=types.FunctionCall(name='run_command', args={'command': 'fixture'}))]),
        types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(
            name='run_command', response={'result': 'fixture result'}))])]
    async def consume(model, config, contents):
        return [r async for r in model.generate_content_async(LlmRequest(model=model.model, config=config, contents=contents))]
    async def exercise():
        await consume(agent.model, agent.generate_content_config, history)
        # The host compactor obtains the registered model rather than the compiled clone.
        await consume(models.get(c['model']), types.GenerateContentConfig(max_output_tokens=16384),
                      [types.Content(role='user', parts=[types.Part(text='Summarize fixture.')])])
    asyncio.run(exercise())
    assert len(captured) == 2
    for call in captured:
        assert call['reasoning_effort'] == 'xhigh'
        assert call['chat_template_kwargs'] == dict(
            enable_thinking=True, reasoning_effort='xhigh', preserve_thinking=True)
        assert 'thinking_token_budget' not in call
    assert captured[0]['temperature'] == 1. and captured[0]['top_p'] == .95
    assert captured[0]['top_k'] == 20
    assistant = next(m for m in captured[0]['messages'] if m['role'] == 'assistant')
    assert assistant['reasoning'] == 'Retained prior reasoning.'


def test_e2b_session_affinity_reaches_native_vllm_header(submission, monkeypatch):
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types
    import httpx
    import litellm

    c = submission | dict(model='gemma-4-E2B-it', tensor_parallel=1, pipeline_parallel=1,
                          data_parallel=6, data_parallel_rank=4)
    server, _ = runtime.server_objects(c)
    command = server.build_cmd()
    assert command[command.index('--data-parallel-size') + 1] == '6'
    assert server.config.tensor_parallel_size == 1  # Organizer omits vLLM's default TP1 flag.
    assert command[command.index('--pipeline-parallel-size') + 1] == '1'
    client = server.create_model_registry(aliases={c['model']: c['model']}, model_prefix='openai/').get(c['model'])
    captured = []
    async def transport(self, request, *args, **kwargs):
        captured.append(request)
        return httpx.Response(200, request=request, json=dict(id='fixture', object='chat.completion', created=1,
            model=c['model'], choices=[dict(index=0, finish_reason='stop', message=dict(role='assistant', content='fixture'))]))
    monkeypatch.setattr(httpx.AsyncClient, 'send', transport)
    monkeypatch.setattr(litellm, 'drop_params', True)
    async def consume():
        return [r async for r in client.generate_content_async(LlmRequest(model=client.model,
            config=types.GenerateContentConfig(max_output_tokens=128),
            contents=[types.Content(role='user', parts=[types.Part(text='fixture')])]))]
    asyncio.run(consume())
    assert len(captured) == 1 and captured[0].headers['X-data-parallel-rank'] == '4'
    assert json.loads(captured[0].content)['messages'] == [{'role': 'user', 'content': 'fixture'}]


def test_call_recording_preserves_real_adk_request_and_response(tmp_path, monkeypatch):
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    request = LlmRequest(model='openai/smoke', contents=[types.Content(role='user', parts=[types.Part(text='fixture')])])
    response = LlmResponse(content=types.Content(role='model', parts=[types.Part(text='fixture response')]))
    async def fake_provider(self, llm_request, *args, **kwargs):
        assert llm_request is request
        yield response
    monkeypatch.setattr(LiteLlm, 'generate_content_async', fake_provider)
    runtime.record_model_calls(tmp_path)
    llm = LiteLlm(model='openai/smoke', api_base='http://127.0.0.1:9/v1', api_key='EMPTY')
    async def consume():
        return [item async for item in llm.generate_content_async(request)]
    assert asyncio.run(consume()) == [response]
    records = [json.loads(line) for line in (tmp_path / 'llm_requests.jsonl').read_text().splitlines()]
    assert [r['type'] for r in records] == ['request', 'response']
    assert records[0]['call_id'] == records[1]['call_id']
    assert records[0]['request']['contents'][0]['parts'][0]['text'] == 'fixture'


@pytest.mark.parametrize('count,requested,expected', [
    (1000, 16384, 16384), (24576, 16384, 8192), (24576, 2048, 2048),
    (24576, None, 8192), (1000, None, 31768), (32000, 16384, 768),
    (32512, 16384, 256), (32768, 16384, None),
])
def test_output_guard_bounds_real_adk_client_calls(tmp_path, monkeypatch, count, requested, expected):
    from google.adk.models.lite_llm import LiteLLMClient

    calls = []
    async def provider(self, **kwargs):
        calls.append(kwargs)
        return 'fixture response'
    monkeypatch.setattr(LiteLLMClient, 'acompletion', provider)
    messages = [{'role': 'user', 'content': 'fixture'}]
    tools = [{'type': 'function', 'function': {'name': 'run_command'}}]
    def tokenize(model, actual_messages, actual_tools, kwargs):
        assert model == 'openai/fixture'
        assert actual_messages is messages and actual_tools is tools
        return count
    monkeypatch.setattr(runtime, 'tokenize_completion', tokenize)
    runtime.guard_output_budget(tmp_path, 32768)
    kwargs = {} if requested is None else {'max_tokens': requested}
    call = LiteLLMClient().acompletion(model='openai/fixture', messages=messages, tools=tools, **kwargs)
    if expected is None:
        with pytest.raises(ValueError, match='no output tokens'):
            asyncio.run(call)
        assert calls == []
    else:
        assert asyncio.run(call) == 'fixture response'
        assert calls[0]['max_tokens'] == expected
        assert count + expected <= 32768
    record = json.loads((tmp_path / 'llm_requests.jsonl').read_text())
    assert record['type'] == 'context_budget'
    assert record['input_tokens'] == count


@pytest.mark.parametrize('adapter',[False,True])
def test_competition_profile_compiles_and_compacts_with_the_same_model(tmp_path, monkeypatch,adapter):
    from adk_submission import compile_submission, validate_directory
    from swegemma.config import build_submission_limits
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.lite_llm import LiteLLMClient
    from google.genai import types
    from litellm import ModelResponse
    from google.adk.apps.app import EventsCompactionConfig
    from google.adk.apps.compaction import _ensure_compaction_summarizer
    from google.adk.events import Event

    profile = Path(__file__).resolve().parents[1] / 'official_adk/profiles/e4b-skills/competition-context'
    if adapter:
        import shutil
        import numpy as np
        from safetensors.numpy import save_file
        destination=tmp_path/'adapter-profile'
        shutil.copytree(profile,destination)
        profile=destination
        weights=profile/'adapters/distilled'
        weights.mkdir(parents=True)
        (weights/'adapter_config.json').write_text(json.dumps(dict(peft_type='LORA',r=1,lora_alpha=1,
            target_modules=['q_proj'],task_type='CAUSAL_LM')))
        save_file({'base_model.model.q_proj.lora_A.weight':np.zeros((1,2),dtype=np.float32),
                   'base_model.model.q_proj.lora_B.weight':np.zeros((2,1),dtype=np.float32)},str(weights/'adapter_model.safetensors'))
        with (profile/'agent.yaml').open('a') as stream:stream.write('\nadapter: distilled\n')
    monkeypatch.setattr(runtime, 'SUBMISSION', profile)
    c = DEFAULTS | dict(model='gemma-4-e4b-it-qat-w4a16-ct', tool_call_parser='gemma4', reasoning_parser='gemma4')
    server, adapters = runtime.server_objects(c)
    models = server.create_model_registry(aliases={c['model']:c['model']},model_prefix='openai/',api_key='EMPTY')
    limits, constraints = build_submission_limits()
    validate_directory(profile,limits=limits)
    def fixture_tool(name):
        def tool():
            raise AssertionError('no tool should execute')
        tool.__name__ = name
        return tool
    tools = {name:fixture_tool(name) for name in ('run_command','read_file','edit_file','write_file','get_status','submit_patch')}
    agent = compile_submission(profile,tools,models,limits=limits,generation_constraints=constraints,adapter_manifest=adapters)
    assert agent.generate_content_config.max_output_tokens == 8192
    observed = []
    async def provider(self,**kwargs):
        observed.append(kwargs)
        return ModelResponse(choices=[dict(index=0,finish_reason='stop',message=dict(role='assistant',content='OK'))])
    monkeypatch.setattr(LiteLLMClient,'acompletion',provider)
    async def generate():
        return [r async for r in agent.model.generate_content_async(LlmRequest(model=agent.model.model,
            config=agent.generate_content_config,contents=[types.Content(role='user',parts=[types.Part(text='fixture')])]))]
    asyncio.run(generate())
    assert observed and observed[0].get('max_completion_tokens') == 8192
    compaction=EventsCompactionConfig(compaction_interval=15,overlap_size=2,token_threshold=14336,event_retention_size=5)
    _ensure_compaction_summarizer(config=compaction,agent=agent)
    event=Event(author='user',content=types.Content(role='user',parts=[types.Part(text='Repair fixture.')]))
    asyncio.run(compaction.summarizer.maybe_summarize_events(events=[event]))
    expected='openai/distilled' if adapter else 'openai/'+c['model']
    assert observed[0]['model']==observed[-1]['model']==agent.canonical_model.model==expected
    assert observed[-1].get('max_completion_tokens') is None
    assert observed[-1]['extra_body']==dict(chat_template_kwargs=dict(enable_thinking=True),thinking_token_budget=16384)


def test_provider_observation_keeps_sampling_and_returns_the_same_real_response(tmp_path, monkeypatch):
    from google.adk.models.lite_llm import LiteLLMClient
    from litellm import ModelResponse

    response = ModelResponse(usage={'prompt_tokens': 1024, 'completion_tokens': 7,
        'total_tokens': 1031, 'prompt_tokens_details': {'cached_tokens': 512}})
    received = []
    async def provider(self, **kwargs):
        received.append(kwargs)
        return response
    monkeypatch.setattr(LiteLLMClient, 'acompletion', provider)
    monkeypatch.setattr(runtime, 'tokenize_completion', lambda *args: 1024)
    runtime.guard_output_budget(tmp_path, 32768)
    arguments = dict(model='openai/fixture', messages=[{'role': 'user', 'content': 'fixture'}],
        tools=[], max_tokens=8192, temperature=1., top_p=.95, seed=42, reasoning_effort='xhigh',
        extra_body={'top_k': 20}, api_key='EMPTY')
    actual = asyncio.run(LiteLLMClient().acompletion(**arguments))
    assert actual is response and received == [arguments]
    rows = [json.loads(line) for line in (tmp_path / 'provider_calls.jsonl').read_text().splitlines()]
    assert rows[1]['usage']['prompt_tokens_details']['cached_tokens'] == 512
    assert rows[0]['parameters']['reasoning_effort'] == 'xhigh'
    assert 'api_key' not in rows[0]['parameters']


@pytest.mark.parametrize('valid',[False,True])
def test_bounded_long_context_token_trace_preserves_sampling_and_retains_invalid_metadata(tmp_path,monkeypatch,valid):
    from google.adk.models.lite_llm import LiteLLMClient
    from litellm import ModelResponse
    counts=iter([128,9000,9000]);current=[0];received=[];responses=[]
    def tokenize(*args):current[0]=next(counts);return current[0]
    async def provider(self,**kwargs):
        received.append(kwargs)
        response=ModelResponse(prompt_token_ids=list(range(current[0])),choices=[dict(index=0,
            finish_reason='stop',message=dict(role='assistant',content='fixture'),
            provider_specific_fields=dict(token_ids=[77,106] if valid else [77]))],
            usage=dict(prompt_tokens=current[0],completion_tokens=2,total_tokens=current[0]+2))
        responses.append(response);return response
    monkeypatch.setattr(runtime,'tokenize_completion',tokenize)
    monkeypatch.setattr(LiteLLMClient,'acompletion',provider)
    runtime.guard_output_budget(tmp_path,32768,token_trace=True)
    extra=dict(top_k=20,chat_template_kwargs=dict(enable_thinking=True))
    arguments=dict(model='openai/fixture',messages=[dict(role='user',content='fixture')],tools=[],
        max_tokens=1024,temperature=1.,top_p=.95,seed=42,extra_body=extra)
    for _ in range(3):assert asyncio.run(LiteLLMClient().acompletion(**arguments)) is responses[-1]
    assert 'return_token_ids' not in extra
    assert received[0]==received[2]==arguments
    assert received[1]==dict(arguments,extra_body=dict(extra,return_token_ids=True))
    rows=[json.loads(line) for line in (tmp_path/'provider_calls.jsonl').read_text().splitlines()]
    traced=[r for r in rows if 'token_trace_valid' in r]
    assert len(traced)==1 and traced[0]['token_trace_valid'] is valid
    assert len(traced[0]['prompt_token_ids'])==9000
    assert traced[0]['output_token_ids']==([77,106] if valid else [77])


def test_tokenizer_receives_tool_schema_and_thinking_template(tmp_path, monkeypatch):
    from io import BytesIO

    messages = [{'role': 'user', 'content': 'fixture'}]
    tools = [{'type': 'function', 'function': {'name': 'run_command'}}]
    def serve_token_count(request, timeout):
        assert request.full_url == 'http://127.0.0.1:8000/tokenize'
        payload = json.loads(request.data)
        assert payload == dict(model='fixture-lora', messages=messages, tools=tools,
                               chat_template_kwargs={'enable_thinking': True})
        return BytesIO(b'{"count":24576}')
    monkeypatch.setattr(runtime, 'urlopen', serve_token_count)
    assert runtime.tokenize_completion('openai/fixture-lora', messages, tools,
        dict(api_base='http://127.0.0.1:8000/v1',
             extra_body={'chat_template_kwargs': {'enable_thinking': True}})) == 24576


def test_adaptive_monitor_hooks_actual_adk_compaction_and_preserves_summary_request(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from google.adk.apps import compaction
    from google.adk.flows.llm_flows import compaction as flow
    from google.adk.models.lite_llm import LiteLLMClient
    from litellm import ModelResponse
    from context_monitor import ContextMonitor, SUMMARY, install

    monitor = ContextMonitor(tmp_path / 'state', tmp_path, 'fixture', 32768, 24000)
    observed = []
    async def native_check(**kwargs):
        observed.append(kwargs['config'].token_threshold)
        return True
    async def native_summary(**kwargs):
        assert SUMMARY.get()['threshold'] == 23000
        await LiteLLMClient().acompletion(model='openai/fixture', messages=[], tools=[], max_tokens=2048)
        return 'original compaction event'
    response = ModelResponse(choices=[dict(index=0, finish_reason='stop',
        message=dict(role='assistant', content='fixture summary'))],
        usage=dict(prompt_tokens=24000, completion_tokens=1000, total_tokens=25000))
    received = []
    async def provider(self, **kwargs):
        received.append(kwargs)
        return response
    monkeypatch.setattr(compaction, '_run_compaction_for_token_threshold_config', native_check)
    monkeypatch.setattr(flow, '_run_compaction_for_token_threshold_config', native_check)
    monkeypatch.setattr(compaction, '_summarize_events_with_trace', native_summary)
    monkeypatch.setattr(LiteLLMClient, 'acompletion', provider)
    monkeypatch.setattr(runtime, 'tokenize_completion', lambda *args: 24000)
    install(monitor)
    runtime.guard_output_budget(tmp_path, 32768, monitor=monitor)
    monitor.failure('fixture_overflow', 24000)
    async def exercise():
        assert await flow._run_compaction_for_token_threshold_config(config=SimpleNamespace(token_threshold=24000))
        assert await compaction._summarize_events_with_trace(events_to_compact=[]) == 'original compaction event'
    asyncio.run(exercise())
    assert observed == [23000]
    assert received == [dict(model='openai/fixture', messages=[], tools=[], max_tokens=2048)]
    assert monitor.state()['successes_since_backoff'] == 1
    assert SUMMARY.get() is None


def test_observation_without_output_guard_keeps_original_competition_request(tmp_path, monkeypatch):
    from google.adk.models.lite_llm import LiteLLMClient
    from litellm import ModelResponse

    response = ModelResponse(usage={'prompt_tokens': 32000, 'completion_tokens': 7,
        'total_tokens': 32007, 'prompt_tokens_details': {'cached_tokens': 512}})
    received = []
    async def provider(self, **kwargs):
        received.append(kwargs)
        return response
    monkeypatch.setattr(LiteLLMClient, 'acompletion', provider)
    monkeypatch.setattr(runtime, 'tokenize_completion', lambda *args: 32000)
    runtime.guard_output_budget(tmp_path, 32768, enforce=False)
    arguments = dict(model='openai/fixture', messages=[{'role': 'user', 'content': 'fixture'}],
        tools=[], max_tokens=8192, temperature=.2, seed=42)
    assert asyncio.run(LiteLLMClient().acompletion(**arguments)) is response
    assert received == [arguments]
    assert not (tmp_path / 'llm_requests.jsonl').exists()
    rows = [json.loads(line) for line in (tmp_path / 'provider_calls.jsonl').read_text().splitlines()]
    assert [row['type'] for row in rows] == ['start', 'finish']
    assert rows[0]['parameters']['max_tokens'] == 8192
    assert rows[1]['usage']['prompt_tokens_details']['cached_tokens'] == 512


def test_mini_profile_compiles_and_uses_native_adk_tool_loop(submission, tmp_path, monkeypatch):
    from adk_submission import compile_submission, validate_directory
    from swegemma.config import build_submission_limits
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    source = tmp_path / 'mini-profile'
    write_mini_submission(source, submission)
    limits, constraints = build_submission_limits()
    validate_directory(source, limits=limits)
    server, adapters = runtime.server_objects(submission)
    server.config.host = '127.0.0.1'
    model = submission['model']
    models = server.create_model_registry(aliases={model: model}, model_prefix='openai/', api_key='EMPTY')
    actions = []
    def run_command(command: str) -> str:
        """Execute a shell command in the task workspace."""
        actions.append(command)
        return 'fixture command result'
    def submit_patch() -> str:
        """Submit the current source diff."""
        actions.append('submit_patch')
        return 'fixture submitted'
    agent = compile_submission(source, dict(run_command=run_command, submit_patch=submit_patch), models,
        limits=limits, generation_constraints=constraints, adapter_manifest=adapters)
    assert agent.name == 'mini_swe'
    assert not agent.sub_agents
    assert agent.generate_content_config.max_output_tokens == 2048
    assert '/workspace' in agent.instruction
    assert '/testbed' not in agent.instruction
    assert 'mswea_bash_command' not in agent.instruction
    turns = []
    async def policy(self, llm_request, *args, **kwargs):
        turns.append(llm_request)
        if len(turns) == 1:
            part = types.Part(function_call=types.FunctionCall(name='run_command', args={'command': 'printf fixture'}))
        elif len(turns) == 2:
            assert any(part.function_response and part.function_response.name == 'run_command'
                       for content in llm_request.contents for part in content.parts)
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
            new_message=types.Content(role='user', parts=[types.Part(text='Repair fixture.')]))]
    events = asyncio.run(run())
    assert actions == ['printf fixture', 'submit_patch']
    assert len(turns) == 3
    assert events[-1].is_final_response()


@pytest.mark.parametrize('competition_settings', [False, True])
@pytest.mark.parametrize('episode_key', [None, 'fixture--lane1'])
@pytest.mark.parametrize('setup_slots', [None, 8])
def test_official_evaluator_wiring_and_result_retention(submission, tmp_path, monkeypatch, competition_settings, episode_key, setup_slots):
    from swegemma.evaluate import Evaluator
    from swegemma.models import TaskResult
    from google.adk.models.lite_llm import LiteLlm
    from swegemma.harness import agent_runner
    import subprocess

    submission['competition_settings'] = competition_settings
    submission['compaction_tokens'] = 14336 if competition_settings else 24576
    submission['workspace_setup_slots'] = setup_slots
    submission['allow_inference_drain'] = True
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    original_setup = agent_runner.setup_container_wheels, agent_runner.setup_baseline_commit
    guarded = []
    monkeypatch.setattr(runtime, 'guard_output_budget', lambda *args, **kwargs: guarded.append(args))

    data = tmp_path / 'data'
    data.mkdir()
    (data / 'tasks.jsonl').write_text(json.dumps(dict(instance_id='fixture', repo='owner/repo',
        base_commit='fixture', problem_statement='Repair fixture', created_at='2026-01-01',
        patch='', test_patch='', version='1')) + '\n')
    monkeypatch.setattr(runtime, 'DATA', data)
    trace = tmp_path / 'upstream-trace.json'
    trace.write_bytes(b'{"fixture":"upstream trace"}\n')
    episode = runtime.WORK / 'episodes' / (episode_key or 'fixture')
    async def fake_actor(self, task, **kwargs):
        import os
        assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
        assert task.instance_id=='fixture' and kwargs=={'unchanged':True}
        assert not (episode/'actor_finished.json').exists()
        return 'actor patch',None,'actor trace'
    monkeypatch.setattr(Evaluator,'_run_agent_sandbox',fake_actor)
    async def fake_evaluation(self, task, **kwargs):
        assert await self._run_agent_sandbox(task,unchanged=True)==('actor patch',None,'actor trace')
        import os
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        boundary=json.loads((episode/'actor_finished.json').read_text())
        assert boundary['instance_id']=='fixture' and boundary['finished_ns']>=boundary['started_ns']
        assert ((agent_runner.setup_container_wheels, agent_runner.setup_baseline_commit) == original_setup) == (setup_slots is None)
        assert self.config.events_compaction_config.token_threshold == submission['compaction_tokens']
        assert self.config.events_compaction_config.event_retention_size == 5
        assert self.config.context_cache_config.cache_intervals == 10
        assert self.config.budget.tool_calls == 200
        assert self.config.budget.turns == 800
        assert kwargs['context'].current_phase
        manager = self.sandbox
        sandbox_id = manager.start()
        workspace = manager.sandboxes[sandbox_id]['workspace']
        for command in (['git', 'init', '-q'], ['git', 'config', 'user.email', 'fixture@example.invalid'],
                        ['git', 'config', 'user.name', 'Fixture']):
            subprocess.run(command, cwd=workspace, check=True)
        (workspace / 'code.py').write_text('before\n')
        subprocess.run(['git', 'add', 'code.py'], cwd=workspace, check=True)
        subprocess.run(['git', 'commit', '-qm', 'baseline'], cwd=workspace, check=True)
        subprocess.run(['git', 'tag', '_swegemma_baseline'], cwd=workspace, check=True)
        (workspace / 'code.py').write_text('agent edit\n')
        manager.stop(sandbox_id)
        partial = (episode / 'workspace.patch').read_text()
        assert '+agent edit' in partial
        # A later verification sandbox must not overwrite the retained agent patch.
        kwargs['context'].set_phase('Verifying')
        verification_id = manager.start()
        manager.stop(verification_id)
        assert (episode / 'workspace.patch').read_text() == partial
        return TaskResult(instance_id=task.instance_id, resolved=True, agent_patch='fixture diff',
                          test_exit_code=0, test_output='fixture passed', trace_json_path=str(trace))
    monkeypatch.setattr(Evaluator, 'evaluate_task', fake_evaluation)
    # Restore instrumentation after this test so the real class is unchanged for others.
    monkeypatch.setattr(LiteLlm, 'generate_content_async', LiteLlm.generate_content_async)
    from google.adk.models.lite_llm import LiteLLMClient
    monkeypatch.setattr(LiteLLMClient, 'acompletion', LiteLLMClient.acompletion)
    monkeypatch.setattr(agent_runner, 'SessionTrace', agent_runner.SessionTrace)
    runtime.evaluate(submission, 'fixture', episode_key)
    assert (agent_runner.setup_container_wheels, agent_runner.setup_baseline_commit) == original_setup
    assert bool(guarded) is not competition_settings
    record = json.loads((episode / 'result.json').read_text())
    assert record['instance_id'] == 'fixture'
    assert record['verification']['resolved'] is True
    assert record['status'] == 'complete'
    assert (episode / 'trajectory.json').read_bytes() == trace.read_bytes()
    assert (episode / 'agent.patch').read_text() == 'fixture diff'
    if episode_key:
        assert not (runtime.WORK / 'episodes/fixture').exists()


def test_inkling_external_sglang_registry_and_logprob_recording(tmp_path, monkeypatch):
    import asyncio
    import inkling_rollouts
    from google.adk.models.lite_llm import LiteLLMClient
    from swegemma.config import build_submission_limits

    options = type('O', (), dict(model_dir=tmp_path, task_minutes=60, reasoning_effort=0.0, top_logprobs=5,
                                 memory_gib=96, setup_slots=4, concurrency=16, max_output_tokens=8192, dynamic_output_budget=False, max_tool_calls=200,
                                 cloak_task_libraries=False, server_name=None, task_source=None))()
    c = inkling_rollouts.config_for(options, [0, 1])
    assert c['cloak_task_libraries'] == [] and c['wheels_dir'] == '/public-wheels'
    options.cloak_task_libraries = True
    cloaked = inkling_rollouts.config_for(options, [0, 1])
    assert {'fastapi', 'rich', 'requests', 'httpx'} <= set(cloaked['cloak_task_libraries'])
    assert cloaked['wheels_dir'] == '/private-input/wheels'  # /private-input is unreadable to acting UIDs
    # --task-source: the cloak names come from that set's repositories, not the training pool.
    external = tmp_path / 'external'
    external.mkdir()
    (external / 'tasks.jsonl').write_text(json.dumps(dict(instance_id='python-statemachine_1', repo='fgmacedo/python-statemachine')) + '\n')
    options.task_source = external
    assert inkling_rollouts.config_for(options, [0, 1])['cloak_task_libraries'] == ['python_statemachine']
    options.task_source = None
    source = tmp_path / 'inkling'
    write_mini_submission(source, c, 'pi')
    assert 'thinking_budget' not in (source / 'agent.yaml').read_text()
    assert '"max_output_tokens": 8192' in (source / 'agent.yaml').read_text()
    monkeypatch.setattr(runtime, 'SUBMISSION', source)
    server, adapters = runtime.server_objects(c)
    assert server.base_url == 'http://inkling-sglang:30000/v1'
    model = server.create_model_registry(aliases={c['model']: c['model']}, model_prefix='openai/',
                                         api_key='EMPTY').get(c['model'])
    assert model._additional_args['extra_body'] == dict(
        chat_template_kwargs=dict(reasoning_effort=0.0), logprobs=True, top_logprobs=5)
    limits, constraints = runtime.submission_limits(c)
    assert 'thinking_config' not in constraints.defaults

    async def fake(self, model, messages, tools, **kwargs):
        return dict(choices=[dict(logprobs=dict(content=[dict(token='a', logprob=-.1)]))])
    monkeypatch.setattr(LiteLLMClient, 'acompletion', fake)
    runtime.record_provider_logprobs(tmp_path)
    asyncio.run(LiteLLMClient().acompletion(model='openai/x', messages=[{'role': 'user', 'content': 'hi'}],
                                            tools=None, api_key='secret'))
    row = json.loads((tmp_path / 'provider_logprobs.jsonl').read_text())
    assert row['response']['choices'][0]['logprobs']['content'][0]['logprob'] == -.1
    assert 'api_key' not in row['request']['parameters']

    # The guard wraps the recorder, so records hold the clamped allowance actually sent.
    (tmp_path / 'provider_logprobs.jsonl').unlink()
    monkeypatch.setattr(runtime, 'tokenize_completion', lambda *args: 30000)
    runtime.guard_output_budget(tmp_path, 32768)
    asyncio.run(LiteLLMClient().acompletion(model='openai/x', messages=[{'role': 'user', 'content': 'hi'}],
                                            tools=None, api_key='secret', max_completion_tokens=32768))
    row = json.loads((tmp_path / 'provider_logprobs.jsonl').read_text())
    assert row['request']['parameters']['max_completion_tokens'] == 2768

    # Submission-faithful mode: budgets are recorded, but the static allowance is sent unchanged.
    monkeypatch.setattr(LiteLLMClient, 'acompletion', fake)
    (tmp_path / 'provider_logprobs.jsonl').unlink()
    runtime.record_provider_logprobs(tmp_path)
    runtime.guard_output_budget(tmp_path, 32768, enforce=False)
    asyncio.run(LiteLLMClient().acompletion(model='openai/x', messages=[{'role': 'user', 'content': 'hi'}],
                                            tools=None, api_key='secret', max_completion_tokens=8192))
    row = json.loads((tmp_path / 'provider_logprobs.jsonl').read_text())
    assert row['request']['parameters']['max_completion_tokens'] == 8192
