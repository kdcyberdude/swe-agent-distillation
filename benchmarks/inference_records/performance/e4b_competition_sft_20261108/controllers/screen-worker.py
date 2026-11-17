import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

sys.path[:0]=['/reproduction/official_adk','/reproduction/sft_data']
import runtime
import replay_adk_compaction as replay

work=Path('/kaggle/working')
(work/'submission').mkdir(exist_ok=True)
config=dict(model='gemma-4-e4b-it-qat-w4a16-ct',pipeline_parallel=1,tensor_parallel=1,
    context_length=32768,gpu_memory_utilization=.90,tool_call_parser='gemma4',reasoning_parser='gemma4',
    native_vllm_python='/usr/bin/python3',native_vllm_cli=True,startup_timeout=900,
    vllm_extra_args=['--language-model-only','--max-num-seqs','64','--max-num-batched-tokens','8192',
        '--enforce-eager','--enable-prefix-caching',
        '--generation-config','vllm','--seed','42'])
(work/'config.json').write_text(json.dumps(config,indent=2)+'\n')
report=dict(status='starting',started=time.time(),summary_model_role='same original E4B used for training-history compaction; trained E4B will compact at evaluation',
    tools_executed=0,cost_bound_seconds=7200,summary_thinking=True)
server=None
children=[]
try:
    runtime.setup_environment()
    server,_=runtime.server_objects(config)
    report['server_command']=server.build_cmd()
    server.start()
    report['status']='screening_summaries'
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    args=SimpleNamespace(tokenizer=Path('/student'),tools=Path('/fixtures/adk-tools.json'),
        corpus=Path('/screen-corpus'),output=work/'screen',repository_root=Path('/protected'),
        model=config['model'],url='http://127.0.0.1:8000',concurrency=8,limit=0,
        shard_count=1,shard_index=0,summary_thinking=True)
    asyncio.run(replay.run(args))
    from actor_acceptance_probe import run as probe_actor_requests
    report['actor_request_validation']=asyncio.run(probe_actor_requests(work,replay.RECIPE))
    report['status']='screen_complete_awaiting_review'
except BaseException as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    raise
finally:
    for child in children:
        if child.poll() is None:child.terminate()
    for child in children:
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    if server:
        runtime.stop_serving(server)
    report['elapsed_seconds']=time.time()-report['started']
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
