import asyncio
import json
from pathlib import Path
import sys
import time
import traceback
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from types import SimpleNamespace

sys.path.insert(0, '/reproduction/official_adk')
sys.path.insert(0, '/reproduction/sft_data')
import runtime
import replay_adk_compaction as replay

work = Path('/kaggle/working')
(work/'submission').mkdir(exist_ok=True)
config = dict(model='gemma-4-31b-it-qat-w4a16-ct', pipeline_parallel=1, tensor_parallel=1,
    context_length=32768, gpu_memory_utilization=.96, tool_call_parser='gemma4', reasoning_parser='gemma4',
    native_vllm_python='/usr/bin/python3', native_vllm_cli=True, startup_timeout=900,
    vllm_extra_args=['--language-model-only','--max-num-seqs','16','--max-num-batched-tokens','8192',
                    '--kv-cache-dtype','fp8_per_token_head','--enforce-eager',
                    '--enable-prefix-caching','--generation-config','vllm','--seed','7'])
(work/'config.json').write_text(json.dumps(config,indent=2))
report = dict(status='starting', started=time.time(), protected_tasks_exposed_to_model=0)
server = None
log = None
def post(path, body):
    request = Request('http://127.0.0.1:8000'+path, data=json.dumps(body).encode(),
                      headers={'Content-Type':'application/json'})
    with urlopen(request, timeout=240) as response:
        return json.load(response)
try:
    runtime.setup_environment()
    server, _ = runtime.server_objects(config)
    report['command'] = server.build_cmd()
    log = Path(server.log_path).open('w+b')
    server.start()
    report['dynamic_budget_checks'] = []
    for text in ['Reply with exactly OK.', 'word ' * 10000 + '\nReply with exactly OK.']:
        messages = [dict(role='user',content=text)]
        count = post('/tokenize', dict(model=config['model'],messages=messages,add_generation_prompt=True,
                                      chat_template_kwargs=dict(enable_thinking=False)))['count']
        payload = dict(model=config['model'],messages=messages,temperature=0,max_tokens=32768,
                       chat_template_kwargs=dict(enable_thinking=False))
        try:
            result = post('/v1/chat/completions',payload)
            overrequest = dict(accepted=True)
        except HTTPError as error:
            overrequest = dict(accepted=False,status=error.code,body=error.read().decode())
            payload.pop('max_tokens')
            result = post('/v1/chat/completions',payload)
        assert result['usage']['total_tokens'] <= 32768
        report['dynamic_budget_checks'].append(dict(prompt_tokens=count,overrequest=overrequest,
            actual_request=payload,response=result))
    report['status'] = 'replaying'
    (work/'report.json').write_text(json.dumps(report,indent=2))
    args = SimpleNamespace(tokenizer=Path('/student'),tools=Path('/fixtures/adk-tools.json'),
        corpus=Path('/corpus'),output=work/'replay-pilot',repository_root=Path('/protected'),
        model=config['model'],url='http://127.0.0.1:8000',concurrency=16,limit=8)
    asyncio.run(replay.run(args))
    report['status'] = 'complete'
except BaseException as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    raise
finally:
    if server:
        server.stop()
    if log:
        log.seek(0)
        (work/'vllm.log').write_bytes(log.read())
        log.close()
    report['elapsed_seconds'] = time.time()-report['started']
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
