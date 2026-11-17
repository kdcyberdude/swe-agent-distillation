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
    tools_executed=0,cost_bound_seconds=43200,summary_thinking=True)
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
    if not all(r.get('http_status')==200 for r in report['actor_request_validation']['results']):
        raise ValueError('Actor request validation failed')
    report['status']='awaiting_local_summary_review'
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    deadline=time.monotonic()+3600
    while not (work/'summary-screen-reviewed.json').exists():
        if time.monotonic()>deadline:
            raise TimeoutError('Local summary review did not complete in60minutes')
        time.sleep(2)
    review=json.loads((work/'summary-screen-reviewed.json').read_text())
    if review.get('proceed') is not True:
        raise ValueError('Summary screen rejected; full replay withheld')
    report.update(status='full_replay',summary_review=review)
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    logs=[]
    for shard in range(4):
        output=work/'replay'/('shard-'+str(shard))
        command=['/opt/adk/bin/python','/reproduction/sft_data/replay_adk_compaction.py',
            '--corpus','/corpus','--tokenizer','/student','--tools','/fixtures/adk-tools.json',
            '--repository-root','/protected','--output',str(output),'--model',config['model'],
            '--concurrency','8','--shard-count','4','--shard-index',str(shard),'--summary-thinking']
        log=(work/('shard-'+str(shard)+'.log')).open('w');logs.append(log)
        children.append(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')))
    codes=[child.wait() for child in children]
    for log in logs:log.close()
    report['shard_returncodes']=codes
    if any(codes):raise RuntimeError('A replay shard failed')
    report['status']='complete'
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
