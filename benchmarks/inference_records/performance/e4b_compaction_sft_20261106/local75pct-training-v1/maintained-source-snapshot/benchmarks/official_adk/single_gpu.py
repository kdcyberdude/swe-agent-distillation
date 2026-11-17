"""Finite QAT/LoRA public-train evaluation on one UUID-leased RTX 5090."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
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
import statistics
import subprocess
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=SOURCE=RECORDS=UUID=None
IMAGE='gemma-swe-adk-perf:0.30.0-split-v1'
TASK_SECONDS=12600
OPTIONS=None


def order_tasks(tasks, history):
    """Use runtime history only; every canonical task remains in the cohort."""
    if not history:return list(tasks)
    times={}
    for row in history:
        elapsed=row.get('elapsed_seconds')
        if isinstance(elapsed,(int,float)) and not isinstance(elapsed,bool) and math.isfinite(elapsed) and elapsed>0:
            times.setdefault(row['instance_id'],[]).append(elapsed)
    estimate={key:statistics.median(values) for key,values in times.items()}
    return sorted(tasks,key=lambda task:-estimate.get(task['instance_id'],0))


def fill_actor_slots(pool, pending, remaining, capacity, evaluate, actor_finished):
    """A verifier keeps its process, but releases its model admission slot."""
    active=sum(not future.done() and not actor_finished(task) for future,task in pending.items())
    while remaining and active<capacity:
        task=remaining.pop(0)
        pending[pool.submit(evaluate,task)]=task
        active+=1


def prepare():
    if OPTIONS.submission_dir:
        candidate=OPTIONS.submission_dir/'candidate.json'
        if candidate.exists() and json.loads(candidate.read_text()).get('requires_local_output_guard') and OPTIONS.competition_settings:
            raise ValueError('This submission requires --no-competition-settings for its local output guard')
    BASE.mkdir(parents=True,exist_ok=False)
    SOURCE.mkdir(mode=0o700)
    names=['runtime.py','agent_profiles.py','context_monitor.py','fork_worker.py','readonly_inputs.py',
           'setup_admission.py','source-lock.json','actor_isolation.py','single_gpu_runtime.py','single_gpu.py','single_gpu_readout.py']
    for name in names:shutil.copyfile(HERE/name,SOURCE/name)
    shutil.copytree(HERE/'profiles',SOURCE/'profiles')
    if OPTIONS.submission_dir:
        if any(path.is_symlink() for path in OPTIONS.submission_dir.rglob('*')):
            raise ValueError('Custom submissions must not contain symlinks')
        shutil.copytree(OPTIONS.submission_dir,SOURCE/'candidate-submission')
    ids=json.loads((ROOT/'benchmarks/task_ids.json').read_text())
    raw=(ROOT/'data/tasks.jsonl').read_bytes()
    tasks=[json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(tasks)==len({t['instance_id'] for t in tasks})
    cohort=[dict(number=ids.index(t['instance_id'])+1,instance_id=t['instance_id'],
                 repo=t['repo'],base_commit=t['base_commit']) for t in tasks]
    if OPTIONS.task_selection:
        cohort=select_tasks(cohort,json.loads(OPTIONS.task_selection.read_text()))
    history=[]
    for path in OPTIONS.history:
        history.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    cohort=order_tasks(cohort,history)
    write(BASE/'cohort.json',cohort)
    write(BASE/'cohort_provenance.json',dict(count=len(cohort),tasks_sha256=hashlib.sha256(raw).hexdigest(),
        task_ids_sha256=hashlib.sha256((ROOT/'benchmarks/task_ids.json').read_bytes()).hexdigest(),
        attempts_per_task_per_model=1,order='runtime_history' if history else 'published',
        task_selection_sha256=hashlib.sha256(OPTIONS.task_selection.read_bytes()).hexdigest()
            if OPTIONS.task_selection else None,
        history=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in OPTIONS.history]))
    write(BASE/'checkpoint_provenance.json',dict(models_root=str(OPTIONS.models_root),
        model_configs={size:hashlib.sha256((OPTIONS.models_root/f'gemma-4-{size}-it-qat-w4a16-ct/config.json').read_bytes()).hexdigest()
                       for size in OPTIONS.models}))
    result=subprocess.run([sys.executable,str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],capture_output=True,text=True)
    (BASE/'queue_at_admission.json').write_text(result.stdout)

def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=str)+'\n')
    temporary.replace(path)


def select_tasks(cohort,numbers):
    """Filter a fixed public cohort without changing its canonical numbering."""
    if (not isinstance(numbers,list) or not numbers or
            any(type(number) is not int for number in numbers) or len(set(numbers))!=len(numbers)):
        raise ValueError('Task selection must be a nonempty list of unique canonical integers')
    available={task['number'] for task in cohort}
    if not set(numbers)<=available:
        raise ValueError('Task selection contains unknown canonical numbers')
    selected=set(numbers)
    return [task for task in cohort if task['number'] in selected]

def call(command,**kwargs):
    return subprocess.check_output(command,text=True,timeout=kwargs.pop('timeout',30),**kwargs).strip()

def retain_run(directory):
    target=RECORDS/directory.name;target.mkdir(parents=True,exist_ok=True)
    for name in ['config.json','server_config.json','launch.json','summary.json','progress.jsonl','episode_index.jsonl',
                 'server.log','vllm_native.log','fork_server.log','fork_ready.json','telemetry.jsonl',
                 'serving_cpu_affinity.json','resource_stop.json','submission.zip','inference_finished.json',
                 'drain-inference.json','inference-drained.json','gpu_released.json','grading_resources.json','timing.json']:
        if (directory/name).is_file():shutil.copyfile(directory/name,target/name)

def episode(directory,name,task):
    sys.path.insert(0,str(ROOT/'benchmarks'))
    import retain_inference
    # Data/lab roots can belong to another checkout; evidence follows the
    # explicit records root selected for this experiment.
    retain_inference.RECORDS=RECORDS.parent
    ep=directory/'episodes'/task['instance_id'];ep.mkdir()
    shutil.copyfile(directory/'server_config.json',ep/'server_config.json')
    command=[sys.executable,str(SOURCE/'fork_worker.py'),'task','--directory',str(directory),
        '--instance',task['instance_id'],'--episode-key',task['instance_id'],'--seconds',str(TASK_SECONDS)]
    began=time.monotonic()
    try:
        with (ep/'cli_stderr.log').open('w') as log:
            proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=TASK_SECONDS+30)
            code=proc.returncode
    except subprocess.TimeoutExpired:
        code=124
    output=ep/'result.json'
    row=json.loads(output.read_text()) if output.exists() else dict(status='infrastructure_error',
        error='Worker exited without official result',worker_exit_code=code)
    if code:
        row.update(worker_exit_code=code)
        if code==124:row.update(status='wrapper_timeout')
    row.update(instance_id=task['instance_id'],task_number=task['number'],model=directory.name,
        elapsed_seconds=time.monotonic()-began,attempt=1)
    write(output,row)
    retained=retain_inference.retain_episode(ep)
    # Preserve additional isolation/worker receipts with the same episode.
    if retained:
        for file in ['actor_isolation.json','actor_stderr.log','actor_finished.json']:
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

def evaluate_model(size,capacity,image_id,cpus,*,memory_gib=None,release=None,grading_resources=None,cancelled=None):
    sys.path.insert(0,str(HERE))
    from local_settings import DEFAULTS
    from agent_profiles import write_mini_submission
    from single_gpu_readout import load_lines,served_model_names,model_identity
    model='gemma-4-'+size+'-it-qat-w4a16-ct'
    directory=BASE/model;directory.mkdir()
    tasks=json.loads((BASE/'cohort.json').read_text())
    worker_capacity=len(tasks) if OPTIONS.overlap_grading else capacity
    memory_gib=memory_gib or OPTIONS.memory_gib
    source_submission=directory/'submission-source'
    config=DEFAULTS|dict(repository_root=str(ROOT),model=model,
        model_dir=str(OPTIONS.models_root/model),harness='adk',agent_profile='mini-swe',
        builtin_submission=True,submission_dir=str(source_submission),task_minutes=OPTIONS.task_minutes,
        max_tool_calls=200,max_turns=500,context_length=32768,competition_settings=OPTIONS.competition_settings,
        compaction_tokens=OPTIONS.compaction_tokens,compaction_interval=15,compaction_overlap=2,compaction_retain_events=5,
        adaptive_compaction=False,tensor_parallel=1,pipeline_parallel=1,data_parallel=1,
        observe_provider_calls=True,tool_call_parser='gemma4',reasoning_parser='gemma4',
        native_vllm_python='/usr/bin/python3',native_vllm_cli=True,
        cpu_threads=len(cpus),memory_gib=memory_gib,workspace_setup_slots=OPTIONS.setup_slots,actor_cpus=cpus[OPTIONS.server_cpus:],
        expected_gpu_count=1,isolate_actor=True,wheels_dir='/public-wheels',
        package_validation_names=['swegemma','adk-submission','adk-eval-core','google-adk','google-genai'],
        concurrent_tasks=capacity,overlap_grading=OPTIONS.overlap_grading,serving_image_id=image_id,
        allow_inference_drain=release is not None,
        vllm_extra_args=['--language-model-only','--max-num-seqs',str(OPTIONS.max_num_seqs),'--max-num-batched-tokens',str(OPTIONS.max_num_batched_tokens),
                        '--enable-prefix-caching','--enable-prompt-tokens-details','--generation-config','vllm','--seed','42'])
    if OPTIONS.submission_dir:
        shutil.copytree(SOURCE/'candidate-submission',source_submission)
        config.update(builtin_submission=False,agent_profile='custom')
    else:
        write_mini_submission(source_submission,config)
    write(directory/'config.json',config);(directory/'config.json').chmod(0o600)
    for p in ['tmp','cache']:(directory/p).mkdir()
    name='gemma-train-baseline-'+size+'-'+str(os.getpid())
    command=['docker','run','-d','--label','gemma_eval_campaign='+BASE.name,'--name',name,'--gpus','device='+UUID,'--network','none',
        '--cpuset-cpus',','.join(map(str,cpus)),'--cpus',str(len(cpus)),'--memory',str(memory_gib)+'g','--memory-swap',str(memory_gib)+'g',
        '--shm-size','8g','-e','CUDA_VISIBLE_DEVICES=0','-e','OMP_NUM_THREADS='+str(OPTIONS.server_cpus),
        '-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS='+str(OPTIONS.server_cpus),
        '-e','GEMMA_SWE_DATA_DIR=/private-input/data','-e','GEMMA_SWE_WHEELS_DIR=/public-wheels','-e','PYTHONDONTWRITEBYTECODE=1',
        '-e','TMPDIR=/kaggle/working/tmp','-e','HF_HOME=/kaggle/working/cache/huggingface',
        '-e','VLLM_CACHE_ROOT=/kaggle/working/cache/vllm','-e','TRITON_CACHE_DIR=/kaggle/working/cache/triton',
        '-e','TORCHINDUCTOR_CACHE_DIR=/kaggle/working/cache/inductor',
        '-e','CUDA_CACHE_PATH=/kaggle/working/cache/cuda','-e','HF_HUB_OFFLINE=1',
        '-v',str(SOURCE)+':/reproduction:ro','-v',str(directory)+':/kaggle/working',
        '-v',str(ROOT/'data')+':/private-input/data:ro',
        '-v',str(ROOT/'data/wheels')+':/public-wheels:ro',
        '-v',config['model_dir']+':/model:ro','-v',str(source_submission)+':/submission-source:ro',
        '--entrypoint','/opt/adk/bin/python',image_id,'/reproduction/single_gpu_runtime.py','serve']
    write(directory/'launch.json',dict(command=command,started_utc=datetime.now(timezone.utc).isoformat(),
        started_monotonic=time.monotonic()))
    parent=None;stopped=threading.Event();limited=threading.Event();thread=None
    rows=[];started=None
    try:
        print('START_SERVER',model,flush=True);call(command,timeout=30)
        ready_by=time.monotonic()+1200
        while not (directory/'server-ready.json').exists():
            if cancelled and cancelled.is_set():raise RuntimeError('Campaign interrupted')
            if call(['docker','inspect','-f','{{.State.Running}}',name])!='true':
                raise RuntimeError('Serving container exited before readiness')
            if time.monotonic()>ready_by:raise TimeoutError('Serving readiness budget exhausted')
            time.sleep(2)
        serving=json.loads((directory/'server_config.json').read_text())
        adapters=serving['adapters']
        models_served=set();unknown_model=False
        report=call(['docker','exec',name,'/opt/adk/bin/python','/reproduction/fork_worker.py',
            'isolate-serving','--cpus',*map(str,cpus[:OPTIONS.server_cpus])],timeout=30)
        write(directory/'serving_cpu_affinity.json',json.loads(report))
        parent_log=(directory/'fork_server.log').open('w')
        parent=subprocess.Popen(['docker','exec',name,'/opt/adk/bin/python','/reproduction/fork_worker.py',
            'serve','--capacity',str(worker_capacity),'--seconds',str(math.ceil(len(tasks)/capacity)*TASK_SECONDS+600)],
            stdout=parent_log,stderr=subprocess.STDOUT)
        ready_by=time.monotonic()+90
        while not (directory/'fork_ready.json').exists():
            if cancelled and cancelled.is_set():raise RuntimeError('Campaign interrupted')
            if parent.poll() is not None or time.monotonic()>ready_by:raise RuntimeError('ADK preload failed')
            time.sleep(.1)
        thread=threading.Thread(target=monitor,args=(name,directory,stopped,limited),daemon=True);thread.start()
        started=time.monotonic()
        write(directory/'timing.json',dict(started_monotonic=started))
        release_requested=None
        def release_gpu():
            nonlocal release_requested
            if release is None or release.is_set():return
            if release_requested is None:
                release_requested=time.monotonic()
                write(directory/'drain-inference.json',dict(all_actor_slots_released=True,
                    requested_monotonic=release_requested))
            if not (directory/'inference-drained.json').exists():
                if time.monotonic()-release_requested>60:raise TimeoutError('Inference drain timed out')
                return
            owners=call(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'])
            if UUID in owners:
                if time.monotonic()-release_requested>60:raise TimeoutError('CUDA owners remain after drain')
                return
            if grading_resources:
                grade_cpus,grade_memory=grading_resources
                call(['docker','update','--cpus',str(len(grade_cpus)),
                    '--cpuset-cpus',','.join(map(str,grade_cpus)),
                    '--memory',str(grade_memory)+'g','--memory-swap',str(grade_memory)+'g',name])
                write(directory/'grading_resources.json',dict(cpus=grade_cpus,memory_gib=grade_memory))
            stopped.set()
            thread.join(timeout=10)
            write(directory/'gpu_released.json',dict(monotonic=time.monotonic(),uuid=UUID,no_compute_owners=True))
            release.set()
        # First two tasks validate isolated actor startup and a real model return.
        # They remain part of the same single-attempt cohort.
        first=tasks[:min(2,capacity)]
        def record(row):
            nonlocal unknown_model
            rows.append(row)
            names,unknown=served_model_names(load_lines(directory/'episodes'/row['instance_id']/'provider_calls.jsonl'))
            models_served.update(names);unknown_model |= unknown
            with (directory/'progress.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
            with (directory/'episode_index.jsonl').open('a') as f:f.write(json.dumps({k:row.get(k) for k in
                ['task_number','instance_id','status','retained_directory']})+'\n')
            summary=dict(model=model,cohort_size=len(tasks),attempted=len(rows),
                official_results=sum('official_result' in r for r in rows),
                resolved=sum(bool(r.get('verification',{}).get('resolved')) for r in rows),
                errors=sum(r.get('status') not in ['complete'] for r in rows),
                elapsed_seconds=time.monotonic()-started,complete=len(rows)==len(tasks),
                accuracy_denominator=len(tasks),concurrent_tasks=capacity,
                **model_identity(models_served,adapters,unknown_model),competition_settings=serving['competition_settings'])
            summary['resolved_percent']=100*summary['resolved']/len(tasks)
            write(directory/'summary.json',summary)
            retain_run(directory)
            print(json.dumps({k:row.get(k) for k in ['task_number','instance_id','status','verification','elapsed_seconds']}),flush=True)
        with ThreadPoolExecutor(max_workers=worker_capacity) as pool:
            futures=[]
            try:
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
                while not ready() and not all(f.done() for f in futures):
                    if cancelled and cancelled.is_set():raise RuntimeError('Campaign interrupted')
                    time.sleep(1)
                if not ready():
                    for f in as_completed(futures):record(f.result())
                    raise RuntimeError('Initial real model/isolated-actor check failed; remaining tasks withheld')
                print('FULL_COHORT',model,'concurrency',capacity,flush=True)
                pending=dict(zip(futures,first));remaining=list(tasks[len(first):])
                def actor_finished(task):
                    return OPTIONS.overlap_grading and (directory/'episodes'/task['instance_id']/'actor_finished.json').exists()
                while pending or remaining:
                    if cancelled and cancelled.is_set():raise RuntimeError('Campaign interrupted')
                    fill_actor_slots(pool,pending,remaining,capacity,
                        lambda task:episode(directory,name,task),actor_finished)
                    futures=list(pending)
                    if not remaining and not (directory/'inference_finished.json').exists() and all(
                            future.done() or actor_finished(task) for future,task in pending.items()):
                        write(directory/'inference_finished.json',dict(
                            elapsed_seconds=time.monotonic()-started,
                            monotonic=time.monotonic(),all_actor_slots_released=True))
                    if (directory/'inference_finished.json').exists():release_gpu()
                    finished,_=wait(pending,timeout=.25,return_when=FIRST_COMPLETED)
                    for future in finished:
                        pending.pop(future)
                        record(future.result())
                    if limited.is_set():raise RuntimeError('Scratch safety stop')
                if not (directory/'inference_finished.json').exists():
                    write(directory/'inference_finished.json',dict(elapsed_seconds=json.loads(
                        (directory/'summary.json').read_text())['elapsed_seconds'],
                        monotonic=time.monotonic(),all_actor_slots_released=True))
            except BaseException:
                for future in futures:future.cancel()
                if (directory/'fork_ready.json').exists():
                    pid=json.loads((directory/'fork_ready.json').read_text())['pid']
                    if type(pid) is int and pid>1:
                        subprocess.run(['docker','exec',name,'kill','-TERM',str(pid)],timeout=5,capture_output=True)
                raise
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
        if started is not None:
            write(directory/'timing.json',dict(started_monotonic=started,finished_monotonic=time.monotonic()))
        retain_run(directory)
    return json.loads((directory/'summary.json').read_text())

def main():
    global ROOT,BASE,SOURCE,RECORDS,UUID,IMAGE,TASK_SECONDS,OPTIONS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repository-root',type=Path,default=ROOT)
    parser.add_argument('--models-root',type=Path,default=Path('/alex/gemma_swe_artifacts/models'))
    parser.add_argument('--records-root',type=Path)
    parser.add_argument('--gpu-uuid',required=True)
    parser.add_argument('--models',nargs='+',choices=['e2b','e4b'],default=['e2b','e4b'])
    parser.add_argument('--e2b-concurrency',type=int,default=128)
    parser.add_argument('--e4b-concurrency',type=int,default=48)
    parser.add_argument('--task-minutes',type=float,default=180)
    parser.add_argument('--history',type=Path,nargs='*',default=[])
    parser.add_argument('--task-selection',type=Path,
        help='JSON list of canonical task numbers; omitted means the complete public cohort')
    parser.add_argument('--submission-dir',type=Path,
        help='Declarative submission to snapshot and evaluate with one selected model')
    parser.add_argument('--cpu-count',type=int,default=24)
    parser.add_argument('--server-cpus',type=int,default=8)
    parser.add_argument('--memory-gib',type=int,default=128)
    parser.add_argument('--setup-slots',type=int,default=4)
    parser.add_argument('--overlap-grading',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--competition-settings',action=argparse.BooleanOptionalAction,default=False,
        help='Opt into public14,336-token compaction; default local mode uses24,576 and a dynamic output guard')
    parser.add_argument('--max-num-seqs',type=int,default=128)
    parser.add_argument('--max-num-batched-tokens',type=int,default=8192)
    parser.add_argument('--image',default=IMAGE)
    OPTIONS=parser.parse_args()
    OPTIONS.compaction_tokens=14336 if OPTIONS.competition_settings else 24576
    if OPTIONS.submission_dir and len(OPTIONS.models)!=1:
        parser.error('A custom submission requires exactly one selected model')
    if len(set(OPTIONS.models))!=len(OPTIONS.models):parser.error('Select each model once')
    positive=[OPTIONS.e2b_concurrency,OPTIONS.e4b_concurrency,OPTIONS.task_minutes,OPTIONS.cpu_count,
              OPTIONS.server_cpus,OPTIONS.memory_gib,OPTIONS.setup_slots,OPTIONS.max_num_seqs,OPTIONS.max_num_batched_tokens]
    if any(not math.isfinite(v) or v<=0 for v in positive):parser.error('Resource and budget values must be positive')
    if OPTIONS.server_cpus>=OPTIONS.cpu_count:parser.error('Reserve separate actor CPUs')
    if OPTIONS.e2b_concurrency>128 or OPTIONS.e4b_concurrency>64 or OPTIONS.max_num_seqs>128 or OPTIONS.setup_slots>16:
        parser.error('Concurrency exceeds the bounded single-GPU experiment limits')
    ROOT=OPTIONS.repository_root.resolve();BASE=OPTIONS.output.resolve();SOURCE=BASE/'sources'
    RECORDS=(OPTIONS.records_root or ROOT/'benchmarks/inference_records')/BASE.name
    UUID=OPTIONS.gpu_uuid;IMAGE=OPTIONS.image;TASK_SECONDS=(OPTIONS.task_minutes+30)*60
    if not BASE.is_relative_to(Path('/alex/gemma_swe_artifacts')):parser.error('Store runtime outputs on the artifact disk')
    if not BASE.name.replace('_','').replace('-','').isalnum():parser.error('Use a simple unique output directory name')
    inventory=call(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader'])
    selected=[line for line in inventory.splitlines() if line.split(',')[0].strip()==UUID]
    if len(selected)!=1 or 'RTX 5090' not in selected[0] or UUID=='GPU-de4ab831-1ea8-9d1b-1077-336952bb134c':
        parser.error('Select an allowed RTX 5090 by exact UUID')
    cpus=sorted(os.sched_getaffinity(0))[:OPTIONS.cpu_count]
    if len(cpus)!=OPTIONS.cpu_count:parser.error('Requested CPU affinity is unavailable')
    pipeline=OPTIONS.overlap_grading and len(OPTIONS.models)>1
    if pipeline and (len(cpus)<=OPTIONS.server_cpus+4 or OPTIONS.memory_gib<8):
        parser.error('Model handoff requires four reserved grading CPUs and at least8GiB RAM')
    active_cpus=cpus[:-4] if pipeline else cpus
    active_memory=OPTIONS.memory_gib*3//4 if pipeline else OPTIONS.memory_gib
    campaign_started=time.monotonic()
    prepare()
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    spec=importlib.util.spec_from_file_location('uuid_lease_launcher',ROOT/'benchmarks/training_perf/run.py')
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    lab=ROOT/'grpo_workstation_lab/orchestration'
    RECORDS.mkdir(parents=True,exist_ok=False);shutil.copytree(SOURCE,RECORDS/'sources')
    for name in ['cohort.json','cohort_provenance.json','checkpoint_provenance.json','queue_at_admission.json']:
        shutil.copyfile(BASE/name,RECORDS/name)
    image_id=call(['docker','image','inspect','-f','{{.Id}}',IMAGE])
    def interrupted(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    summaries=[];model_futures=[];cancelled=threading.Event()
    model_pool=ThreadPoolExecutor(max_workers=len(OPTIONS.models))
    try:
        with launcher.gpu_leases(lab,[UUID]) as leases:
            assert not json.loads((lab/'state.json').read_text()).get('active_lab_jobs'),'Active lab owner'
            assert UUID not in call(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']),'GPU owned'
            admission=dict(uuid=UUID,leases=leases,image=IMAGE,image_id=image_id,cpu_affinity=cpus,
                host_memory_cap_GiB=OPTIONS.memory_gib,model_order=OPTIONS.models,
                concurrency={'e2b':OPTIONS.e2b_concurrency,'e4b':OPTIONS.e4b_concurrency},
                pipeline_grading=pipeline,active_model_cpus=active_cpus,active_model_memory_gib=active_memory,
                source_sha256={str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in SOURCE.rglob('*') if p.is_file()},
                gpu_before=call(['nvidia-smi','--id='+UUID,'--query-gpu=name,memory.total,power.limit','--format=csv']),
                started_utc=datetime.now(timezone.utc).isoformat())
            write(BASE/'admission.json',admission);write(RECORDS/'admission.json',admission)
            try:
                for index,size in enumerate(OPTIONS.models):
                    assert UUID not in call(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']),'GPU still owned'
                    capacity=OPTIONS.e2b_concurrency if size=='e2b' else OPTIONS.e4b_concurrency
                    release=threading.Event() if OPTIONS.overlap_grading else None
                    grading=(cpus[-4:],OPTIONS.memory_gib-active_memory) if pipeline and index<len(OPTIONS.models)-1 else None
                    future=model_pool.submit(evaluate_model,size,capacity,image_id,active_cpus,
                        memory_gib=active_memory,release=release,grading_resources=grading,cancelled=cancelled)
                    model_futures.append(future)
                    while not future.done():
                        if release is not None:
                            if release.wait(.25):break
                        else:time.sleep(.25)
                    if future.done():future.result()
                if UUID in call(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']):
                    raise RuntimeError('CUDA owner remains before GPU lease release')
                write(BASE/'gpu_campaign_finished.json',dict(monotonic=time.monotonic(),
                    no_compute_owners=UUID not in call(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'])))
            except BaseException:
                cancelled.set()
                for future in model_futures:
                    with contextlib.suppress(BaseException):future.result()
                raise
        # Remaining CPU grades do not hold the GPU lease once all servers drain.
        queue=subprocess.run([sys.executable,str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],capture_output=True,text=True)
        write(BASE/'queue_at_gpu_release.json',dict(returncode=queue.returncode,stdout=queue.stdout,stderr=queue.stderr))
        summaries=[future.result() for future in model_futures]
        write(BASE/'completion.json',dict(complete=True,summaries=summaries,
            wall_seconds=time.monotonic()-campaign_started))
    except BaseException as error:
        cancelled.set()
        write(BASE/'completion.json',dict(complete=False,error=repr(error),summaries=summaries))
        raise
    finally:
        model_pool.shutdown(wait=True,cancel_futures=True)
        for name in ['completion.json','gpu_campaign_finished.json','queue_at_gpu_release.json']:
            if (BASE/name).exists():shutil.copyfile(BASE/name,RECORDS/name)
        result=subprocess.run([sys.executable,str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],capture_output=True,text=True)
        (BASE/'queue_at_completion.json').write_text(result.stdout)
    print('CAMPAIGN_COMPLETE',flush=True)


if __name__=='__main__':main()
