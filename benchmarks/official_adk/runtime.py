"""Container-side serving and single-task evaluation using the organizer packages."""

import argparse
import asyncio
from dataclasses import replace
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
from urllib.request import Request, urlopen

from agent_profiles import archive_submission, write_evaluation_budget


WORK = Path('/kaggle/working')
DATA = Path(os.environ.get('GEMMA_SWE_DATA_DIR', '/kaggle/input/competitions/gemma-4-developer-agent'))
SUBMISSION = WORK / 'submission'
SOURCE = Path('/submission-source')


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, default=str) + '\n')


def setup_environment():
    values = dict(TRANSFORMERS_NO_TF='1', TRANSFORMERS_NO_FLAX='1', TRANSFORMERS_OFFLINE='1',
                  VLLM_NO_USAGE_STATS='1', VLLM_WORKER_MULTIPROC_METHOD='spawn',
                  VLLM_ENGINE_READY_TIMEOUT_S='1200', VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS='1',
                  NCCL_DEBUG='WARN', LITELLM_LOCAL_MODEL_COST_MAP='True', LITELLM_TELEMETRY='False',
                  LITELLM_LOG='WARNING', OPENAI_API_KEY='EMPTY', LOCAL_API_KEY='EMPTY',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', OTEL_SDK_DISABLED='true',
                  OTEL_PYTHON_DISABLED='true')
    os.environ.update(values)
    (WORK / 'tmp').mkdir(parents=True, exist_ok=True)
    import litellm
    litellm.drop_params = True


def submission_limits(c):
    from swegemma.config import build_submission_limits

    limits, constraints = build_submission_limits()
    if c['model'] in ('Qwen3.8-27B-FP8', 'Inkling-2-Mini'):
        constraints = replace(constraints, thinking_budget=None,
                              defaults={k: v for k, v in constraints.defaults.items() if k != 'thinking_config'})
    return limits, constraints


def prepare_submission(c):
    from adk_submission.discovery import discover_declared_models
    from adk_submission.yaml_loader import load_yaml
    import yaml

    shutil.rmtree(SUBMISSION, ignore_errors=True)  # A resumed run reuses its working directory.
    shutil.copytree(SOURCE, SUBMISSION)
    declared = discover_declared_models(SUBMISSION)
    if not c['builtin_submission'] and declared != {c['model']}:
        raise ValueError(f"Custom submission declares {declared}, expected {c['model']}")
    switching_starter = c['builtin_submission'] and declared != {c['model']}
    generation = {k: c[k] for k in ('max_output_tokens', 'temperature', 'top_p', 'seed') if c[k] is not None}
    if switching_starter or generation or c['thinking_budget'] is not None:
        # Resolve !include with the organizer loader, then change only agent fields.
        updates = []
        def update(value):
            if isinstance(value, dict):
                if value.get('name') and ('model' in value or value.get('agent_class') == 'LlmAgent'):
                    value['model'] = c['model']
                    if switching_starter:
                        value.pop('adapter', None)
                    cfg = value.setdefault('generate_content_config', {})
                    cfg.update(generation)
                    if c['thinking_budget'] is not None:
                        cfg.setdefault('thinking_config', {})['thinking_budget'] = c['thinking_budget']
                for child in value.values():
                    update(child)
            elif isinstance(value, list):
                for child in value:
                    update(child)
        for path in sorted(SUBMISSION.rglob('*')):
            if path.suffix in ('.yaml', '.yml'):
                value = load_yaml(path, SUBMISSION)
                if isinstance(value, dict) and value.get('name'):
                    update(value)
                    updates.append((path, value))
        for path, value in updates:
            path.write_text(yaml.safe_dump(value, sort_keys=False))
        if switching_starter:
            shutil.rmtree(SUBMISSION / 'adapters', ignore_errors=True)
    # Export the actual agent and per-task budgets used by this run.
    from adk_submission import validate_directory
    write_evaluation_budget(SUBMISSION, c)
    validate_directory(SUBMISSION, limits=submission_limits(c)[0])
    archive_submission(SUBMISSION, WORK / 'submission.zip')


def server_objects(c):
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    adapters = discover_adapters(SUBMISSION, adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    entries = adapters.adapters
    ranks = [info.rank for info in entries.values() if info.rank is not None and info.rank > 0]
    extra = ['--pipeline-parallel-size', str(c['pipeline_parallel']), '--served-model-name', c['model']]
    if c.get('data_parallel', 1) > 1:
        extra += ['--data-parallel-size', str(c['data_parallel'])]
    extra += c.get('vllm_extra_args', [])
    if c['model'] == 'gemma-4-12b-it-qat-w4a16-ct':
        extra += ['--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}']
    class RuntimeServer(VllmServer):
        def build_cmd(self):
            command = super().build_cmd()
            if c.get('native_vllm_python'):
                command[0] = c['native_vllm_python']
            if c.get('native_vllm_cli'):
                command[2:3] = ['vllm.entrypoints.cli.main', 'serve']
            return command
        def create_model_registry(self, *args, **kwargs):
            models = super().create_model_registry(*args, **kwargs)
            if c['model'] == 'Qwen3.8-27B-FP8':
                for model in models.get_all():
                    model._additional_args.update(extra_body=dict(reasoning_effort='xhigh', top_k=20,
                        chat_template_kwargs=dict(enable_thinking=True, reasoning_effort='xhigh',
                                                  preserve_thinking=True)))
            if c.get('extra_body'):
                # External OpenAI-compatible servers (e.g. SGLang): reasoning effort, logprobs.
                for model in models.get_all():
                    model._additional_args['extra_body'] = dict(
                        model._additional_args.get('extra_body') or {}, **c['extra_body'])
            if c.get('data_parallel_rank') is not None:
                for model in models.get_all():
                    model._additional_args['extra_headers'] = {'X-data-parallel-rank': str(c['data_parallel_rank'])}
            return models
    external = c.get('external_server')  # {'host', 'port'} of an already-running server
    server = RuntimeServer(VllmConfig(
        model='/model', host=external['host'] if external else '0.0.0.0',
        port=external['port'] if external else 8000, tool_call_parser=c['tool_call_parser'],
        reasoning_parser=c['reasoning_parser'], max_model_len=c['context_length'], dtype='bfloat16',
        gpu_memory_utilization=c['gpu_memory_utilization'], enable_auto_tool_choice=True,
        enable_lora=bool(entries), max_loras=max(1, len(entries)), max_lora_rank=max(ranks, default=128),
        scheduler_reserve_full_isl=False, tensor_parallel_size=c['tensor_parallel'],
        startup_timeout=c['startup_timeout'], extra_args=extra,
    ), adapter_manifest=adapters)
    return server, adapters


def stop_serving(server):
    # The official stop method unlinks its log. Keep an open descriptor so
    # shutdown messages are retained too.
    path = Path(server.log_path)
    source = path.open('rb') if path.is_file() else None
    try:
        server.stop()
    finally:
        if source is not None:
            with source, (WORK / 'vllm_native.log').open('wb') as destination:
                shutil.copyfileobj(source, destination)


def wait_for_serving(server, allow_drain=False):
    drained = False
    while True:
        if not drained:
            if allow_drain and (WORK / 'drain-inference.json').exists():
                stop_serving(server)
                drained = True
                (WORK / 'inference-drained.json').write_text(json.dumps(dict(
                    monotonic=time.monotonic(),server_stopped=True)) + '\n')
            elif server.process.poll() is not None:
                raise RuntimeError('vLLM exited')
        # Keep this PID namespace alive for independent CPU verifiers.
        time.sleep(1)


def serve(c):
    import hashlib
    if c.get('external_server'):
        gpu_names = []
    elif c.get('expected_gpu_count', 6) == 1:
        probe = "import torch,json; print(json.dumps([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))"
        gpu_names = json.loads(subprocess.check_output([c['native_vllm_python'], '-c', probe], text=True))
    else:
        import torch
        gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]

    lock = json.loads(Path('/reproduction/source-lock.json').read_text())
    wh = Path('/wheelhouse')
    if sorted(p.name for p in wh.glob('*.whl')) != lock['wheelhouse']['filenames']:
        raise ValueError('Wheelhouse file set differs from the pinned organizer reference')
    for name, digest in lock['wheelhouse']['inspected_sha256'].items():
        if hashlib.sha256((wh / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Inspected wheel changed: {name}')
    checked = set(c.get('package_validation_names', lock['package_versions']))
    actual = {}
    for package, expected in lock['package_versions'].items():
        try:
            actual[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual[package] = None
        if package in checked and actual[package] != expected:
            raise ValueError(f'Unexpected installed version: {package}')
    if not c.get('external_server') and len(gpu_names) != c.get('expected_gpu_count', 6):
        raise ValueError('Unexpected allocated GPU count')
    prepare_submission(c)
    server, adapters = server_objects(c)
    provenance = dict(c, packages=actual, reference_package_versions=lock['package_versions'],
                      gpu_names=gpu_names,
                      adapters=sorted(adapters.adapters) if adapters is not None else [],
                      native_server_log_path=server.log_path,
                      server_command=server.build_cmd())
    (WORK / 'server_config.json').write_text(json.dumps(provenance, indent=2))
    def stop(signum, frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if c.get('external_server'):
        # The model runs in its own container; this process only keeps the
        # actor PID namespace alive once the external endpoint answers.
        deadline = time.monotonic() + c['startup_timeout']
        while True:
            try:
                with urlopen(server.base_url + '/models', timeout=5) as response:
                    (WORK / 'server-ready.json').write_text(json.dumps(dict(
                        ready_at=time.time(), external_models=json.load(response))))
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError('External model server did not become ready')
                time.sleep(5)
        while True:
            time.sleep(60)
    try:
        server.start()
        (WORK / 'server-ready.json').write_text(json.dumps({'ready_at': time.time()}))
        wait_for_serving(server, c.get('allow_inference_drain',False))
    finally:
        stop_serving(server)


def tokenize_completion(model, messages, tools, kwargs):
    payload = dict(model=model.removeprefix('openai/'), messages=messages)
    if tools:
        payload['tools'] = tools
    for key in ('tool_choice', 'chat_template', 'chat_template_kwargs', 'add_generation_prompt',
                'continue_final_message', 'add_special_tokens'):
        value = (kwargs.get('extra_body') or {}).get(key, kwargs.get(key))
        if value is not None:
            payload[key] = value
    endpoint = kwargs['api_base'].rstrip('/').removesuffix('/v1') + '/tokenize'
    request = Request(endpoint, data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=120) as response:
        return int(json.load(response)['count'])


def guard_output_budget(episode, context_length, enforce=True, monitor=None, token_trace=False):
    from google.adk.models.lite_llm import LiteLLMClient

    original = LiteLLMClient.acompletion
    trace_started=False
    async def bounded(self, model, messages, tools, **kwargs):
        nonlocal trace_started
        started_ns = time.monotonic_ns()
        count = await asyncio.to_thread(tokenize_completion, model, messages, tools, kwargs)
        if monitor is not None:
            monitor.preflight(count)
        if enforce:
            key = 'max_completion_tokens' if kwargs.get('max_completion_tokens') is not None else 'max_tokens'
            requested = kwargs.get(key) or context_length
            available = context_length - count
            append(episode / 'llm_requests.jsonl', dict(type='context_budget', input_tokens=count,
                   context_length=context_length, requested_output_tokens=requested,
                   allowed_output_tokens=max(0, min(requested, available))))
            if available <= 0:
                raise ValueError(f'Tokenized ADK prompt ({count}) leaves no output tokens')
            kwargs[key] = min(requested, available)
        trace_this_call=token_trace and not trace_started and count>=8192 and not kwargs.get('stream')
        if trace_this_call:
            trace_started=True
            kwargs['extra_body']=dict(kwargs.get('extra_body') or {},return_token_ids=True)
        call_id = time.time_ns()
        observed = dict(call_id=call_id, client_started_ns=started_ns, model_started_ns=time.monotonic_ns(),
                        model=model, prompt_tokens=count,
                        parameters={k: kwargs[k] for k in ('max_tokens', 'max_completion_tokens', 'temperature',
                            'top_p', 'seed', 'reasoning_effort', 'stream', 'extra_body') if k in kwargs})
        if monitor is not None:
            from context_monitor import SUMMARY
            observed['call_kind'] = 'summary' if SUMMARY.get() is not None else 'actor'
        append(episode / 'provider_calls.jsonl', dict(type='start', **observed))
        try:
            response = await original(self, model=model, messages=messages, tools=tools, **kwargs)
        except BaseException as error:
            append(episode / 'provider_calls.jsonl', dict(type='error', call_id=call_id,
                   finished_ns=time.monotonic_ns(), error=type(error).__name__))
            if monitor is not None:
                monitor.error(error, count)
            raise
        usage = getattr(response, 'usage', None)
        tokens={}
        if trace_this_call:
            prompt_ids=getattr(response,'prompt_token_ids',None)
            choices=getattr(response,'choices',[])
            generated=(getattr(choices[0],'provider_specific_fields',None) or {}).get('token_ids') if choices else None
            valid=(isinstance(prompt_ids,list) and isinstance(generated,list) and usage is not None
                and len(prompt_ids)==count==usage.prompt_tokens and len(generated)==usage.completion_tokens
                and len(prompt_ids)+len(generated)<=context_length
                and all(type(token) is int and token>=0 for token in prompt_ids+generated))
            tokens=dict(token_trace_valid=valid,prompt_token_ids=prompt_ids,output_token_ids=generated)
        append(episode / 'provider_calls.jsonl', dict(type='finish', call_id=call_id,
               finished_ns=time.monotonic_ns(), usage=usage.model_dump(mode='json') if usage else None,
               streaming=bool(kwargs.get('stream')),**tokens))
        if monitor is not None:
            monitor.response(response, count)
        return response
    LiteLLMClient.acompletion = bounded


def record_provider_logprobs(episode):
    """Keep each provider request and full response, including token logprobs."""
    from google.adk.models.lite_llm import LiteLLMClient

    original = LiteLLMClient.acompletion
    path = episode / 'provider_logprobs.jsonl'
    def dump(value):
        return value.model_dump(mode='json') if hasattr(value, 'model_dump') else value
    async def recorded(self, model, messages, tools, **kwargs):
        call_id = time.time_ns()
        request = dict(model=model, messages=messages, tools=tools,
                       parameters={k: v for k, v in kwargs.items() if k not in ('api_key',)})
        response = await original(self, model=model, messages=messages, tools=tools, **kwargs)
        if not kwargs.get('stream'):
            append(path, dict(call_id=call_id, finished_ns=time.monotonic_ns(),
                              request=request, response=dump(response)))
            return response
        async def chunks():
            collected = []
            try:
                async for chunk in response:
                    collected.append(dump(chunk))
                    yield chunk
            finally:
                append(path, dict(call_id=call_id, finished_ns=time.monotonic_ns(),
                                  request=request, stream_chunks=collected))
        return chunks()
    LiteLLMClient.acompletion = recorded


def record_model_calls(episode):
    from google.adk.models.lite_llm import LiteLlm
    original = LiteLlm.generate_content_async
    async def recorded(self, llm_request, *args, **kwargs):
        call_id = time.time_ns()
        append(episode / 'llm_requests.jsonl', {'type': 'request', 'call_id': call_id,
               'request': llm_request.model_dump(mode='python', exclude={'tools_dict'}, exclude_none=True)})
        async for response in original(self, llm_request, *args, **kwargs):
            append(episode / 'llm_requests.jsonl', {'type': 'response', 'call_id': call_id,
                   'response': response.model_dump(mode='python', exclude_none=True)})
            yield response
    LiteLlm.generate_content_async = recorded


def install_repeat_stop(context_class, episode, limit):
    """Training only (`max_repeated_calls`): the `limit`-th identical tool call in a row (same tool, same arguments)
    ends the episode through the harness's own tool-call budget stop, after that call returns; noted in
    repeat_stop.json. The tools keep their signatures (functools.wraps), so the agent sees the same schemas."""
    import dataclasses
    import functools
    import inspect
    original = context_class.create_tools

    def create_tools(self):
        tools = original(self)
        seen = dict(last=None, count=0)

        def note(name, args, kwargs):
            key = json.dumps([name, args, kwargs], sort_keys=True, default=str)
            seen['count'] = seen['count'] + 1 if key == seen['last'] else 1
            seen['last'] = key
            if seen['count'] >= limit and self.budget is not None:
                self.budget = dataclasses.replace(self.budget, tool_calls=self.tool_calls_used)
                (episode / 'repeat_stop.json').write_text(json.dumps(dict(
                    tool=name, repeats=seen['count'], tool_calls=self.tool_calls_used)))

        def wrap(name, fn):
            if inspect.iscoroutinefunction(fn):
                @functools.wraps(fn)
                async def tool(*args, **kwargs):
                    result = await fn(*args, **kwargs)
                    note(name, args, kwargs)
                    return result
            else:
                @functools.wraps(fn)
                def tool(*args, **kwargs):
                    result = fn(*args, **kwargs)
                    note(name, args, kwargs)
                    return result
            return tool
        return {name: wrap(name, fn) for name, fn in tools.items()}
    context_class.create_tools = create_tools


def evaluate(c, instance, episode_key=None):
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator
    from swegemma.models import load_tasks
    from swegemma.context import SwegemmaContext
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from adk_eval_core.tracing import SessionTrace
    from swegemma.harness import agent_runner

    key = episode_key or instance
    if not re.fullmatch(r'[A-Za-z0-9_-]+', key):
        raise ValueError('Episode key must be a single safe directory name')
    episode = WORK / 'episodes' / key
    episode.mkdir(parents=True, exist_ok=True)
    if c.get('record_logprobs'):
        # Installed before the output guard so records show the clamped max_tokens actually sent.
        record_provider_logprobs(episode)
    if c.get('adaptive_compaction'):
        from context_monitor import ContextMonitor, install
        monitor = ContextMonitor('/compaction-state', episode, c['model'], c['context_length'], c['compaction_tokens'])
        install(monitor)
        guard_output_budget(episode, c['context_length'], monitor=monitor,
                            **({'token_trace':True} if c.get('trace_provider_token_ids') else {}))
    elif not c['competition_settings']:
        # enforce=False records budgets but sends the static allowance, as the organizer host does.
        guard_output_budget(episode, c['context_length'], enforce=c.get('dynamic_output_budget', True),
                            **({'token_trace':True} if c.get('trace_provider_token_ids') else {}))
    elif c.get('observe_provider_calls'):
        guard_output_budget(episode, c['context_length'], enforce=False)
    if c.get('max_repeated_calls'):
        install_repeat_stop(SwegemmaContext, episode, c['max_repeated_calls'])
    if c.get('isolate_actor'):
        from actor_isolation import install
        install(episode, instance.rsplit('_', 1)[0].lower().replace('-', '_'), c.get('cloak_task_libraries') or ())
    record_model_calls(episode)
    class DurableTrace(SessionTrace):
        def record_event(self, event):
            super().record_event(event)
            append(episode / 'events.jsonl', event.model_dump(mode='json', exclude_none=True))
    agent_runner.SessionTrace = DurableTrace
    if c.get('data_parallel', 1) > 1:
        import hashlib
        rank = int.from_bytes(hashlib.sha256(instance.encode()).digest()[:4], 'little') % c['data_parallel']
        c = c | dict(data_parallel_rank=rank)
        append(episode / 'model_route.jsonl', dict(instance_id=instance, data_parallel_rank=rank,
               policy='Stable SHA256 task affinity for actor and compaction calls'))
    server, adapters = server_objects(c)  # Client registry only; does not start another server.
    # Internal clients connect to loopback, using the same model and adapter registry.
    if not c.get('external_server'):
        server.config.host = '127.0.0.1'
    models = server.create_model_registry(aliases={c['model']: c['model']}, model_prefix='openai/', api_key='EMPTY')
    limits, constraints = submission_limits(c)
    config = EvalConfig(
        tasks_path=DATA / 'tasks.jsonl', snapshots_dir=DATA / 'snapshots', results_dir=episode / 'official',
        submission_dir=SUBMISSION, models=models, sandbox='subprocess', wheels_dir=Path(c.get('wheels_dir') or DATA / 'wheels'),
        graph_dir=str(DATA / 'graphs'), embeddings_dir=str(DATA / 'embeddings'),
        timeout_seconds=c['command_timeout'], verification_timeout_seconds=c['verification_timeout'],
        max_time_minutes=c['task_minutes'], max_tool_calls=c['max_tool_calls'] or 200,
        max_turns=c['max_turns'] or 800, limits=limits, generation_constraints=constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=None if c['no_compaction'] else EventsCompactionConfig(
            compaction_interval=c['compaction_interval'], overlap_size=c['compaction_overlap'],
            token_threshold=c['compaction_tokens'], event_retention_size=c['compaction_retain_events']),
    )
    evaluator = Evaluator(config)
    # The official actor returns before verification begins. Record that
    # boundary without changing either its inputs or the verifier's behavior.
    original_run_agent = evaluator._run_agent_sandbox
    async def observed_run_agent(*args, **kwargs):
        started_ns = time.monotonic_ns()
        try:
            return await original_run_agent(*args, **kwargs)
        finally:
            if c.get('allow_inference_drain'):
                # Only this task child changes environment; serving and other
                # actors retain their GPU visibility. Verification stays CPU-only.
                os.environ['CUDA_VISIBLE_DEVICES'] = ''
            marker = episode / 'actor_finished.json'
            temporary = marker.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(instance_id=instance,
                started_ns=started_ns, finished_ns=time.monotonic_ns())) + '\n')
            temporary.replace(marker)
    evaluator._run_agent_sandbox = observed_run_agent
    task = next(t for t in load_tasks(config.tasks_path) if t.instance_id == instance)
    if c.get('task_hint'):  # OPD training only (run.py --hints): added to this episode's statement, never evaluation.
        import dataclasses
        task = dataclasses.replace(task, problem_statement=task.problem_statement.rstrip() + '\n\n' + c['task_hint'])
    context = SwegemmaContext(docker_manager=evaluator.sandbox, container_id='',
        problem_statement=task.problem_statement, hints_text=task.hints_text or '', task=task, repo=task.repo,
        graph_dir=config.graph_dir, embeddings_dir=config.embeddings_dir, budget=config.budget, harness=config.harness)
    original_stop = evaluator.sandbox.stop
    def preserve_then_stop(sandbox_id):
        paths = evaluator.sandbox.sandboxes.get(sandbox_id)
        try:
            if paths and context.current_phase != 'Verifying':
                workspace = paths['workspace']
                patch = subprocess.run(['git', 'diff', '--binary', '_swegemma_baseline'], cwd=workspace,
                                       capture_output=True, timeout=10)
                if patch.returncode == 0:
                    (episode / 'workspace.patch').write_bytes(patch.stdout)
        finally:
            original_stop(sandbox_id)
    evaluator.sandbox.stop = preserve_then_stop
    from contextlib import nullcontext
    setup = nullcontext()
    if c.get('workspace_setup_slots') is not None:
        from setup_admission import limit_setup
        setup = limit_setup(episode, c['workspace_setup_slots'])
    with setup:
        result = asyncio.run(evaluator.evaluate_task(task, context=context))
    raw = result.model_dump(mode='python', exclude={'trace'})
    (episode / 'agent.patch').write_text(result.agent_patch or '')
    if result.trace_json_path and Path(result.trace_json_path).is_file():
        shutil.copyfile(result.trace_json_path, episode / 'trajectory.json')
    (episode / 'verification_pytest.log').write_text(result.test_output or '')
    record = dict(instance_id=instance, model=c['model'], harness='adk',
                  status='error' if result.test_exit_code == -1 else 'complete',
                  verification={'resolved': result.resolved, 'pytest_exit_code': result.test_exit_code},
                  official_result=raw)
    (episode / 'result.json').write_text(json.dumps(record, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('serve', 'task'))
    parser.add_argument('instance', nargs='?')
    parser.add_argument('--episode-key')
    args = parser.parse_args()
    c = json.loads((WORK / 'config.json').read_text())
    setup_environment()
    if args.mode == 'serve':
        serve(c)
    else:
        evaluate(c, args.instance, args.episode_key)


if __name__ == '__main__':
    main()
