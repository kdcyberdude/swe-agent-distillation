"""One source-pinned external SFT cycle; no protected-task-driven selection."""
import gc,hashlib,json,math,os,shutil,signal,subprocess,sys,time,traceback
from collections import Counter
from pathlib import Path

root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
work=state/'active-cycle-v8';snapshot=state/'cycle-sources-v8'
python='/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python'
uuid='GPU-1738707b-dfa6-96df-839a-a291d4272011'
image='sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9'
model='gemma-4-e4b-it-qat-w4a16-ct'
records=root/'benchmarks/inference_records'
started=time.monotonic()
def interrupted(signum,frame):raise KeyboardInterrupt('Cycle interrupted')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2,default=str)+'\n');temporary.replace(path)
work.mkdir(exist_ok=False);snapshot.mkdir(exist_ok=False)
(snapshot/'benchmarks').mkdir()
for directory in ('official_adk','sft_data'):
    shutil.copytree(root/'benchmarks'/directory,snapshot/'benchmarks'/directory,ignore=shutil.ignore_patterns('__pycache__'))
(snapshot/'benchmarks/training_perf').mkdir()
for name in ('e4b_compaction_lora.py','e4b_sft_mfu.py','inference_adk_flops.py'):
    shutil.copyfile(root/'benchmarks/training_perf'/name,snapshot/'benchmarks/training_perf'/name)
shutil.copyfile(state/'qualification-controller-v6.py',snapshot/'qualification-controller.py')
shutil.copyfile(state/'capacity-v4.py',snapshot/'capacity.py')
shutil.copyfile(__file__,snapshot/'cycle.py')
shutil.copyfile(root/'benchmarks/task_ids.json',snapshot/'benchmarks/task_ids.json')
status=dict(status='running',phase='waiting_for_batch_qualification',supersedes=str(state/'active-cycle-v7/status.json'),resume_qualification_fix=str(state/'repeatability-deterministic-v2/report.json'),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
    decision='User-authorized full external LoRA cycle. Short probes cannot establish full-corpus capacity, continuation correctness or task accuracy. Complete three epochs; select the epoch checkpoint with lowest external validation task-mean NLL (ties choose earlier epoch). Never select on protected129 results.',
    bounds=dict(gpu_uuid=uuid,training_cpu_cores=8,training_memory_gib=128,qualification_seconds=1200,training_seconds=259200,
        evaluation_cpu_cores=24,evaluation_memory_gib=128,evaluation_seconds_per_model=40000,task_minutes=180,max_tool_calls=200,
        compaction_seconds=14400,public_tasks=129,protected_repositories=4),
    source_sha256={str(p.relative_to(snapshot)):sha(p) for p in snapshot.rglob('*') if p.is_file()},stages=[])
save(work/'status.json',status)
train_env=dict(os.environ,PYTHONPATH=str(state/'tensorboard-deps')+':'+str(state/'deps')+':/alex/gemma_swe_artifacts/e4b_distillation_20261106/deps',
    HF_HUB_OFFLINE='1',HF_HOME=str(state/'hf-cache'),UNSLOTH_COMPILE_LOCATION=str(state/'unsloth-cache'),
    TOKENIZERS_PARALLELISM='false',UNSLOTH_DISABLE_STATISTICS='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',UV_CACHE_DIR=str(state/'uv-cache'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
normal_env=dict(os.environ);normal_env.pop('PYTHONPATH',None)
normal_env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def run(name,command,seconds,env=normal_env):
    status.update(phase=name,elapsed_seconds=time.monotonic()-started);save(work/'status.json',status)
    began=time.monotonic()
    with (work/(name+'.log')).open('w') as log:
        child=subprocess.Popen(command,cwd=lab,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=child.wait(timeout=seconds)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=120)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise
    status['stages'].append(dict(name=name,command=command,returncode=code,elapsed_seconds=time.monotonic()-began))
    save(work/'status.json',status)
    if code:raise RuntimeError(name+' exited '+str(code))

def evaluate(name,submission):
    output=state/('eval-'+name+'-v8')
    try:
        run('eval-'+name,[python,str(snapshot/'benchmarks/official_adk/skill_accuracy.py'),'evaluate',
            '--run',str(output),'--submission',str(submission),'--split',str(snapshot/'benchmarks/official_adk/skill_eval/split.json'),
            '--partition','all','--repository',str(lab),'--records-root',str(records),'--gpu-uuid',uuid,'--image',image,
            '--scoring-mask',str(snapshot/'benchmarks/official_adk/skill_eval/scoring-mask.json'),
            '--timeout-seconds','40000','--output',str(work/(name+'-metrics.json'))],40180)
    finally:
        containers=subprocess.check_output(['docker','ps','-aq','--filter','label=gemma_eval_campaign='+output.name],text=True,timeout=30).split()
        for container in containers:
            info=json.loads(subprocess.check_output(['docker','inspect',container],text=True,timeout=30))[0]
            if any(m.get('Source')==str(output/'sources') and m.get('Destination')=='/reproduction' for m in info['Mounts']):
                subprocess.run(['docker','stop','-t','15',container],capture_output=True,timeout=40)
                subprocess.run(['docker','rm',container],capture_output=True,timeout=30)
    result=json.loads((work/(name+'-metrics.json')).read_text())
    assert result['cohort_size']==129 and result['regression_tasks']==98 and result['contract_valid']
    assert result['finetuning'] is (name=='trained'),result.get('served_models')
    expected='distilled' if name=='trained' else model
    assert result['served_models']==[expected],result['served_models']
    return result
try:
    deadline=time.monotonic()+3900
    while True:
        performance_path=state/'batch-pass-v2/status.json'
        performance=json.loads(performance_path.read_text()) if performance_path.exists() else {}
        if performance.get('status')=='failed':raise RuntimeError('Batch qualification failed: '+performance.get('error','unknown'))
        if performance.get('status')=='complete':break
        if time.monotonic()>deadline:raise TimeoutError('One-hour bounded batch qualification did not complete')
        time.sleep(10)
    selected_microbatch=performance['selected_microbatch']
    assert selected_microbatch in (1,2,4)
    assert performance.get('sustained_qualification_passed') is True
    sustained=json.loads(Path(performance['sustained_measurement']).read_text())
    assert sustained['status']=='complete' and sustained['sustained_seconds']==600
    assert len(sustained['minutes'])==10 and sustained['telemetry']['coverage']
    assert sustained['telemetry']['board_energy_j'] is not None
    successful=[r for r in performance['profiles'] if r['microbatch']==selected_microbatch
        and r.get('sustained_qualification',{}).get('passed')]
    assert successful and all(r['returncode']==0 and r['status'] in ('bounded_stop','wall_budget_exhausted') for r in successful)
    qualified=[r for r in performance['profiles'] if r['microbatch']==selected_microbatch and r.get('numerical_comparison',{}).get('passed')]
    assert qualified
    assert json.loads((state/'training-qualification-v6/report.json').read_text())['status']=='complete'
    save(work/'performance-selection.json',dict(selected_microbatch=selected_microbatch,
        effective_batch=4,epochs=3,rank=32,performance=performance,
        policy='Fastest batch layout passing matched32-update diagnostics. The45% sustained MFU target is measured, not a gate that prevents authorized learning.',
        prior_capacity_resume_qualification=str(state/'training-qualification-v6/report.json')))
    completion=state/'e4b-summary-full-controller-v11.json'
    receipt=json.loads(completion.read_text());assert receipt['returncode']==0,receipt['returncode']
    assert json.loads((state/'e4b-summary-full-v11/report.json').read_text())['status']=='complete'
    corpus=state/'corpus-task-anchor-v1'
    audit=json.loads((corpus/'similarity-audit.json').read_text())
    assert audit['above_threshold']==0
    assert audit['train_sha256']==sha(corpus/'train.jsonl') and audit['validation_sha256']==sha(corpus/'validation.jsonl')
    audit_repos=[{json.loads(line)['source']['repo'].lower() for line in (corpus/(split+'.jsonl')).open()} for split in ('train','validation')]
    assert not audit_repos[0]&audit_repos[1]
    protected_repos={'fastapi/fastapi','textualize/rich','encode/httpx','psf/requests'}
    assert not (audit_repos[0]|audit_repos[1])&protected_repos
    save(work/'repository-boundary-audit.json',dict(train_repositories=len(audit_repos[0]),validation_repositories=len(audit_repos[1]),
        overlap=0,protected_repository_tasks=0,lexical_audit_sha256=sha(corpus/'similarity-audit.json')))
    assert sha(Path('/alex/gemma_swe_artifacts/models')/model/'config.json')=='7f0cd2d17bdb0d5adc6db8e7168bb9a9aa68a6c4ad879d80ecf83e6819c893d3'
    sys.path.insert(0,str(snapshot/'benchmarks/training_perf'))
    from e4b_compaction_lora import cohorts
    train,validation,inputs=cohorts(state/'e4b-summary-full-v11/replay')
    summary={name:dict(tasks=len({r['source']['instance_id'] for r in rows}),windows=len(rows),kinds=Counter(r['kind'] for r in rows),
        families=dict(Counter(r['axes']['family'] for r in rows)),input_tokens=sum(r['token_count'] for r in rows),
        target_tokens=sum(r['target_tokens'] for r in rows),max_tokens=max(r['token_count'] for r in rows),
        max_target_tokens=max(r['target_tokens'] for r in rows)) for name,rows in [('train',train),('validation',validation)]}
    assert summary['train']['tasks']>=1000 and summary['validation']['tasks']>=100
    available=set(summary['train']['families'])
    assert len(available-{'general_repair'})>=9,available
    summary['input_sha256']=inputs
    summary['pilot_extrapolation_seconds']=3*summary['train']['input_tokens']/3630.87
    summary['eta_scope']='Input-token extrapolation from the short all-text pilot; three epochs; not measured end-to-end, excludes validation and saving overhead.'
    save(work/'dataset.json',summary)
    del train,validation;gc.collect()
    status['selected_microbatch']=selected_microbatch
    status['training_source_scope']='Same model/loss/update code; added synchronized step bounds and architecture-based useful-work metadata.'
    assert sha(snapshot/'benchmarks/training_perf/e4b_compaction_lora.py')==performance['source_sha256']['e4b_compaction_lora.py']
    assert sha(snapshot/'benchmarks/training_perf/e4b_sft_mfu.py')==performance['source_sha256']['e4b_sft_mfu.py']
    trainer=snapshot/'benchmarks/training_perf/e4b_compaction_lora.py'
    trainout=state/'full-train-v8'
    run('full-training',[python,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-compaction-three-epoch-v8',
        '--gpus','5','--timeout','259200','--',python,str(trainer),'--data',str(state/'e4b-summary-full-v11/replay'),
        '--output',str(trainout),'--effective-batch','4','--epochs','3','--microbatch',str(selected_microbatch),'--padded-tokens','32768',
        '--max-seconds','250000','--validation-windows','64','--checkpoint-steps','500','--validation-interval','500','--full-validation','--tensorboard-dir',str(state/'tensorboard/three-epoch-v4')],259320,train_env)
    manifest=json.loads((trainout/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['full_training_complete'] and manifest['epochs_completed']==3
    assert manifest['source_sha256']==sha(trainer) and manifest['input_sha256']==inputs
    submission=state/'trained-submission-v8'
    shutil.copytree(snapshot/'benchmarks/official_adk/profiles/e4b-skills/competition-context',submission)
    assert len(manifest['validation_epochs'])==3
    selected=min(manifest['validation_epochs'],key=lambda r:(r['metrics']['task_mean_nll'],r['epoch']))
    steps_per_epoch=math.ceil(manifest['cohorts']['train']['windows']/4)
    selected_checkpoint=trainout/('step-%06d'%(selected['epoch']*steps_per_epoch))
    adapter=selected_checkpoint/'adapter'
    assert adapter.is_dir()
    save(work/'checkpoint-selection.json',dict(policy='Lowest external validation epoch-end task_mean_nll; tie earlier epoch. No protected evaluation inputs.',
        selected_epoch=selected['epoch'],checkpoint=str(selected_checkpoint),metrics=selected['metrics'],
        candidates=manifest['validation_epochs'],training_manifest_sha256=sha(trainout/'manifest.json')))
    shutil.copytree(adapter,submission/'adapters/distilled')
    with (submission/'agent.yaml').open('a') as stream:stream.write('\nadapter: distilled\n')
    candidate=json.loads((submission/'candidate.json').read_text())
    candidate.update(variant='workflow-e4b-self-compaction-lora-v8',finetuning=True,accuracy_qualified=False,
        checkpoint=str(selected_checkpoint),checkpoint_selection_sha256=sha(work/'checkpoint-selection.json'),training_manifest_sha256=sha(trainout/'manifest.json'),
        adapter_sha256={p.name:sha(p) for p in adapter.iterdir() if p.is_file()})
    candidate['files_sha256']={name:sha(submission/name) for name in candidate['files_sha256']}
    save(submission/'candidate.json',candidate)
    local_submission=state/'local-trained-submission-v8'
    shutil.copytree(snapshot/'benchmarks/official_adk/profiles/e4b-skills/dynamic-context',local_submission)
    shutil.copytree(adapter,local_submission/'adapters/distilled')
    with (local_submission/'agent.yaml').open('a') as stream:stream.write('\nadapter: distilled\n')
    local_candidate=json.loads((local_submission/'candidate.json').read_text())
    local_candidate.update(variant='workflow-self-compaction-lora-local75pct-v8',finetuning=True,
        accuracy_qualified=False,checkpoint=str(selected_checkpoint),compaction_tokens=24576,
        requires_local_output_guard=True,competition_settings=False,
        checkpoint_selection_sha256=sha(work/'checkpoint-selection.json'))
    local_candidate['files_sha256']={name:sha(local_submission/name) for name in local_candidate['files_sha256']}
    save(local_submission/'candidate.json',local_candidate)
    save(work/'local-inference.json',dict(submission=str(local_submission),compaction_tokens=24576,
        context_length=32768,output_budget='Dynamic remaining context',competition_settings=False,
        prompt_origin='Measured GEPA-inspired workflow; no formal GEPA package run or fresh accuracy claim.'))
    baseline=evaluate('baseline',snapshot/'benchmarks/official_adk/profiles/e4b-skills/competition-context')
    trained=evaluate('trained',submission)
    sys.path.insert(0,str(snapshot/'benchmarks/official_adk'))
    from skill_accuracy import compare
    result=dict(status='complete',raw_comparison=compare(baseline|dict(cases=baseline['raw_cases']),trained|dict(cases=trained['raw_cases'])),
        qualified_comparison=compare(baseline,trained),baseline=baseline,trained=trained,training=manifest,
        target_raw_success_fraction=.5,target_met=trained['resolved']>=math.ceil(129*.5),
        interpretation='One checkpoint selected by predeclared external-validation epoch-end task-mean NLL, one matched129-task run per checkpoint. Public development set, not private competition accuracy. No protected-task-driven data or checkpoint selection. LoRA MFU counts base matrix work only.')
    for entry in (baseline,trained):
        entry['observed_board_energy_j']=entry['mean_power_w']*entry['telemetry_observed_seconds'] if entry['mean_power_w'] is not None else None
    save(work/'results.json',result)
    status.update(status='complete',phase='complete',elapsed_seconds=time.monotonic()-started,results=str(work/'results.json'))
except BaseException as error:
    status.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-started)
    raise
finally:
    save(work/'status.json',status)
