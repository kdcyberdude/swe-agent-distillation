"""Finite original-QAT public-train evaluation on one UUID-leased RTX 5090."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
BASE=Path('/alex/gemma_swe_artifacts/train_baseline_e2b_e4b_20261106_v4')
SOURCE=BASE/'sources'
RECORDS=ROOT/'benchmarks/inference_records/train_baseline_e2b_e4b_20261106_v4'
UUID='GPU-1738707b-dfa6-96df-839a-a291d4272011'
IMAGE='gemma-swe-adk-perf:0.30.0-split-v1'
TASK_SECONDS=12600

def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=str)+'\n')
    temporary.replace(path)

def call(command,**kwargs):
    return subprocess.check_output(command,text=True,timeout=kwargs.pop('timeout',30),**kwargs).strip()

def retain_run(directory):
    target=RECORDS/directory.name;target.mkdir(parents=True,exist_ok=True)
    for name in ['config.json','server_config.json','summary.json','progress.jsonl','episode_index.jsonl',
                 'server.log','vllm_native.log','fork_server.log','fork_ready.json','telemetry.jsonl',
                 'serving_cpu_affinity.json','resource_stop.json','submission.zip']:
        if (directory/name).is_file():shutil.copyfile(directory/name,target/name)

def episode(directory,name,task):
    sys.path.insert(0,str(ROOT/'benchmarks'))
    from retain_inference import retain_episode
    ep=directory/'episodes'/task['instance_id'];ep.mkdir()
    shutil.copyfile(directory/'server_config.json',ep/'server_config.json')
    command=[sys.executable,str(SOURCE/'fork_worker.py'),'task','--directory',str(directory),
        '--instance',task['instance_id'],'--episode-key',task['instance_id'],'--seconds',str(TASK_SECONDS)]
    began=time.monotonic()
    with (ep/'cli_stderr.log').open('w') as log:
        proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=TASK_SECONDS+30)
    output=ep/'result.json'
    row=json.loads(output.read_text()) if output.exists() else dict(status='infrastructure_error',
        error='Worker exited without official result',worker_exit_code=proc.returncode)
    if proc.returncode:
        row.update(worker_exit_code=proc.returncode)
        if proc.returncode==124:row.update(status='wrapper_timeout')
    row.update(instance_id=task['instance_id'],task_number=task['number'],model=directory.name,
        elapsed_seconds=time.monotonic()-began,attempt=1)
    write(output,row)
    retained=retain_episode(ep)
    # Preserve additional isolation/worker receipts with the same episode.
    if retained:
        for file in ['actor_isolation.json','actor_stderr.log']:
            if (ep/file).exists():shutil.copyfile(ep/file,retained/file)
    row['retained_directory']=str(retained)
    return row

def monitor(name,directory,stopped,limited):
    while not stopped.is_set():
        try:
            gpu=call(['nvidia-smi','--id='+UUID,
                '--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu',
                '--format=csv,noheader,nounits'],timeout=5)
            metrics=call(['docker','exec',name,'curl','-fsS','--max-time','3','http://127.0.0.1:8000/metrics'],timeout=5)
            selected={}
            for line in metrics.splitlines():
                if line.startswith('vllm:') and any(k in line.split('{')[0].split()[0] for k in [
                    'num_requests_running','num_requests_waiting','kv_cache_usage_perc','generation_tokens_total',
                    'prompt_tokens_total','num_preemptions_total','request_success_total','prefix_cache_hits_total']):
                    key,value=line.rsplit(' ',1);selected[key]=float(value)
            row=dict(at=time.time(),monotonic=time.monotonic(),gpu_csv=gpu,vllm=selected,
                free_disk_bytes=shutil.disk_usage(directory).free)
            with (directory/'telemetry.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if row['free_disk_bytes']<64*2**30:
                limited.set();write(directory/'resource_stop.json',dict(reason='64GiB scratch margin',**row))
                return
        except Exception as error:
            with (directory/'telemetry.jsonl').open('a') as f:f.write(json.dumps(dict(at=time.time(),error=str(error)))+'\n')
        stopped.wait(3)

def evaluate_model(size,capacity,image_id,cpus):
    sys.path.insert(0,str(ROOT/'benchmarks/official_adk'))
    from local_settings import DEFAULTS
    from agent_profiles import write_mini_submission
    model='gemma-4-'+size+'-it-qat-w4a16-ct'
    directory=BASE/model;directory.mkdir()
    source_submission=directory/'submission-source'
    config=DEFAULTS|dict(repository_root=str(ROOT),model=model,
        model_dir='/alex/gemma_swe_artifacts/models/'+model,harness='adk',agent_profile='mini-swe',
        builtin_submission=True,submission_dir=str(source_submission),task_minutes=180,
        max_tool_calls=100,max_turns=500,context_length=32768,competition_settings=True,
        compaction_tokens=14336,compaction_interval=15,compaction_overlap=2,compaction_retain_events=5,
        adaptive_compaction=False,tensor_parallel=1,pipeline_parallel=1,data_parallel=1,
        observe_provider_calls=True,tool_call_parser='gemma4',reasoning_parser='gemma4',
        native_vllm_python='/usr/bin/python3',native_vllm_cli=True,
        cpu_threads=24,memory_gib=128,workspace_setup_slots=4,actor_cpus=cpus[8:],
        concurrent_tasks=capacity,serving_image_id=image_id,
        vllm_extra_args=['--language-model-only','--max-num-seqs','64','--max-num-batched-tokens','8192',
                        '--enable-prefix-caching','--generation-config','vllm','--seed','42'])
    write_mini_submission(source_submission,config)
    write(directory/'config.json',config);(directory/'config.json').chmod(0o600)
    for p in ['tmp','cache']:(directory/p).mkdir()
    write(directory/'config.json',config)
    name='gemma-train-baseline-'+size+'-'+str(os.getpid())
    command=['docker','run','-d','--label','gemma_eval_campaign=train_baseline_20261106_v4','--name',name,'--gpus','device='+UUID,'--network','none',
        '--cpuset-cpus',','.join(map(str,cpus)),'--cpus','24','--memory','128g','--memory-swap','128g',
        '--shm-size','8g','-e','CUDA_VISIBLE_DEVICES=0','-e','OMP_NUM_THREADS=8',
        '-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=8','-e','PYTHONDONTWRITEBYTECODE=1',
        '-e','TMPDIR=/kaggle/working/tmp','-e','HF_HOME=/kaggle/working/cache/huggingface',
        '-e','VLLM_CACHE_ROOT=/kaggle/working/cache/vllm','-e','TRITON_CACHE_DIR=/kaggle/working/cache/triton',
        '-e','TORCHINDUCTOR_CACHE_DIR=/kaggle/working/cache/inductor',
        '-e','CUDA_CACHE_PATH=/kaggle/working/cache/cuda','-e','HF_HUB_OFFLINE=1',
        '-v',str(SOURCE)+':/reproduction:ro','-v',str(directory)+':/kaggle/working',
        '-v',str(ROOT/'data')+':/private-input/data:ro',
        '-v',str(ROOT/'data/wheels')+':/public-wheels:ro',
        '-v',config['model_dir']+':/model:ro','-v',str(source_submission)+':/submission-source:ro',
        '--entrypoint','/opt/adk/bin/python',image_id,'/reproduction/bootstrap.py','serve']
    write(directory/'launch.json',dict(command=command,started_utc=datetime.now(timezone.utc).isoformat()))
    parent=None;stopped=threading.Event();limited=threading.Event();thread=None
    rows=[];started=None
    try:
        print('START_SERVER',model,flush=True);call(command,timeout=30)
        ready_by=time.monotonic()+1200
        while not (directory/'server-ready.json').exists():
            if call(['docker','inspect','-f','{{.State.Running}}',name])!='true':
                raise RuntimeError('Serving container exited before readiness')
            if time.monotonic()>ready_by:raise TimeoutError('Serving readiness budget exhausted')
            time.sleep(2)
        report=call(['docker','exec',name,'/opt/adk/bin/python','/reproduction/fork_worker.py',
            'isolate-serving','--cpus',*map(str,cpus[:8])],timeout=30)
        write(directory/'serving_cpu_affinity.json',json.loads(report))
        parent_log=(directory/'fork_server.log').open('w')
        parent=subprocess.Popen(['docker','exec',name,'/opt/adk/bin/python','/reproduction/fork_worker.py',
            'serve','--capacity',str(capacity),'--seconds',str(math.ceil(129/capacity)*TASK_SECONDS+600)],
            stdout=parent_log,stderr=subprocess.STDOUT)
        ready_by=time.monotonic()+90
        while not (directory/'fork_ready.json').exists():
            if parent.poll() is not None or time.monotonic()>ready_by:raise RuntimeError('ADK preload failed')
            time.sleep(.1)
        thread=threading.Thread(target=monitor,args=(name,directory,stopped,limited),daemon=True);thread.start()
        started=time.monotonic()
        tasks=json.loads((BASE/'cohort.json').read_text())
        # First two scheduled tasks validate the complete real model/tool/grader path.
        # They are scored as the same single attempt, then the remaining cohort starts.
        first=tasks[:2]
        def record(row):
            rows.append(row)
            with (directory/'progress.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
            with (directory/'episode_index.jsonl').open('a') as f:f.write(json.dumps({k:row.get(k) for k in
                ['task_number','instance_id','status','retained_directory']})+'\n')
            summary=dict(model=model,cohort_size=129,attempted=len(rows),
                official_results=sum('official_result' in r for r in rows),
                resolved=sum(bool(r.get('verification',{}).get('resolved')) for r in rows),
                errors=sum(r.get('status') not in ['complete'] for r in rows),
                elapsed_seconds=time.monotonic()-started,complete=len(rows)==129,
                accuracy_denominator=129,concurrent_tasks=capacity,finetuning=False,adapters=[])
            summary['resolved_percent']=100*summary['resolved']/129
            write(directory/'summary.json',summary)
            retain_run(directory)
            print(json.dumps({k:row.get(k) for k in ['task_number','instance_id','status','verification','elapsed_seconds']}),flush=True)
        with ThreadPoolExecutor(max_workers=capacity) as pool:
            futures=[pool.submit(episode,directory,name,t) for t in first]
            # Admit the remaining tasks once real inference and isolated actor
            # startup work, without waiting for two long agent sessions to finish.
            def ready():
                isolated=all((directory/'episodes'/t['instance_id']/'actor_isolation.json').exists() for t in first)
                returned=False
                for t in first:
                    calls=directory/'episodes'/t['instance_id']/'provider_calls.jsonl'
                    if calls.exists():
                        for line in calls.read_text().splitlines():
                            try:r=json.loads(line)
                            except json.JSONDecodeError:continue
                            returned |= r.get('type')=='finish' and bool(r.get('usage'))
                return isolated and returned
            while not ready() and not all(f.done() for f in futures):time.sleep(1)
            if not ready():
                for f in as_completed(futures):record(f.result())
                raise RuntimeError('Initial real model/isolated-actor check failed; remaining tasks withheld')
            print('FULL_COHORT',model,'concurrency',capacity,flush=True)
            futures.extend(pool.submit(episode,directory,name,t) for t in tasks[2:])
            for future in as_completed(futures):
                record(future.result())
                if limited.is_set():raise RuntimeError('Scratch safety stop')
    finally:
        stopped.set()
        if thread:thread.join(timeout=10)
        if parent and parent.poll() is None:
            with contextlib.suppress(Exception):
                pid=json.loads((directory/'fork_ready.json').read_text())['pid']
                subprocess.run(['docker','exec',name,'kill','-TERM',str(pid)],timeout=5,capture_output=True)
            with contextlib.suppress(subprocess.TimeoutExpired):parent.wait(timeout=15)
        with (directory/'server.log').open('w') as log:
            subprocess.run(['docker','logs',name],stdout=log,stderr=subprocess.STDOUT,timeout=30)
        subprocess.run(['docker','stop','--time','15',name],capture_output=True,timeout=30)
        with (directory/'server.log').open('w') as log:
            subprocess.run(['docker','logs',name],stdout=log,stderr=subprocess.STDOUT,timeout=30)
        subprocess.run(['docker','rm',name],capture_output=True,timeout=30)
        retain_run(directory)
    return json.loads((directory/'summary.json').read_text())

def main():
    def interrupted(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    spec=importlib.util.spec_from_file_location('uuid_lease_launcher',ROOT/'benchmarks/training_perf/run.py')
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    lab=ROOT/'grpo_workstation_lab/orchestration'
    cpus=sorted(os.sched_getaffinity(0))[:24]
    assert len(cpus)==24
    RECORDS.mkdir(parents=True,exist_ok=True)
    shutil.copytree(SOURCE,RECORDS/'sources')
    for name in ['cohort.json','cohort_provenance.json','checkpoint_provenance.json','queue_at_admission.json']:shutil.copyfile(BASE/name,RECORDS/name)
    image_id=call(['docker','image','inspect','-f','{{.Id}}',IMAGE])
    with launcher.gpu_leases(lab,[UUID]) as leases:
        assert not json.loads((lab/'state.json').read_text()).get('active_lab_jobs'),'Active lab owner'
        assert UUID not in call(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']),'GPU owned'
        admission=dict(uuid=UUID,current_index=0,canonical_index=5,leases=leases,
            image=IMAGE,image_id=image_id,cpu_affinity=cpus,host_memory_cap_GiB=128,
            model_order=['e2b','e4b'],concurrency={'e2b':32,'e4b':12},
            source_sha256={str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in SOURCE.rglob('*') if p.is_file()},
            gpu_before=call(['nvidia-smi','--id='+UUID,'--query-gpu=name,memory.total,power.limit','--format=csv']),
            started_utc=datetime.now(timezone.utc).isoformat())
        write(BASE/'admission.json',admission);write(RECORDS/'admission.json',admission)
        summaries=[]
        try:
            for size,capacity in [('e2b',32),('e4b',12)]:
                summaries.append(evaluate_model(size,capacity,image_id,cpus))
            write(BASE/'completion.json',dict(complete=True,summaries=summaries))
        except BaseException as error:
            write(BASE/'completion.json',dict(complete=False,error=repr(error),summaries=summaries))
            raise
        finally:
            shutil.copyfile(BASE/'completion.json',RECORDS/'completion.json')
    result=subprocess.run([sys.executable,str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],capture_output=True,text=True)
    (BASE/'queue_at_completion.json').write_text(result.stdout)
    print('CAMPAIGN_COMPLETE',flush=True)

if __name__=='__main__':main()
