"""Bounded, source-pinned microbatch qualification on the owned single5090."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
work=state/'batch-pass-v2'
source=work/'sources'
python='/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python'
started=time.monotonic()
work.mkdir(exist_ok=False)
source.mkdir()
for name in ('e4b_compaction_lora.py','e4b_sft_mfu.py','inference_adk_flops.py'):
    shutil.copyfile(root/'benchmarks/training_perf'/name,source/name)
shutil.copyfile(__file__,source/'controller.py')
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:8]))
env=dict(os.environ,PYTHONPATH=str(state/'tensorboard-deps')+':'+str(state/'deps')+':/alex/gemma_swe_artifacts/e4b_distillation_20261106/deps',
    HF_HUB_OFFLINE='1',HF_HOME=str(state/'hf-cache'),UNSLOTH_COMPILE_LOCATION=str(state/'unsloth-cache'),
    TOKENIZERS_PARALLELISM='false',UNSLOTH_DISABLE_STATISTICS='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',
    UV_CACHE_DIR=str(state/'uv-cache'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
status=dict(status='running',phase='microbatch1',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
    bounds=dict(gpu_uuid='GPU-1738707b-dfa6-96df-839a-a291d4272011',gpu_seconds=3600,cpu_cores=8,memory_gib=128,
                configurations=[1,2,4],effective_batch=4,context=32768),
    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()},
    quality_tolerances=dict(validation_nll_margin=.01,lora_B_relative_l2=.05),profiles=[])


def save():
    status['elapsed_seconds']=time.monotonic()-started
    temporary=work/'status.json.tmp'
    temporary.write_text(json.dumps(status,indent=2)+'\n')
    temporary.replace(work/'status.json')


def launch(label,microbatch,stop_after,max_seconds,resume=None):
    output=work/label
    command=[python,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-'+label+'-20261107-v2',
        '--gpus','5','--timeout',str(max_seconds+180),'--',python,str(source/'e4b_compaction_lora.py'),
        '--data',str(state/'e4b-summary-full-v11/replay'),'--output',str(output),
        '--effective-batch','4','--epochs','3','--microbatch',str(microbatch),'--padded-tokens','32768',
        '--max-seconds',str(max_seconds),'--stop-after-steps',str(stop_after),'--validation-windows','4',
        '--checkpoint-steps','32','--tensorboard-dir',str(state/'tensorboard'/label)]
    if resume:command+=['--resume',str(resume)]
    queue=subprocess.run([python,str(root/'benchmarks/training_perf/gpu_queue.py'),'status'],capture_output=True,text=True,timeout=30)
    status.update(phase=label,command=command,queue_admission=queue.stdout)
    save()
    prior=state/'batch-pass-v1'/label
    prior_job=lab/'benchmarks/results/training_perf'/('e4b-'+label+'-20261107-v1')
    if label in ('batch-m1','batch-m2') and prior.exists():
        deadline=time.monotonic()+900
        while not (prior_job/'receipt.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Retained candidate did not close')
            time.sleep(2)
        receipt=json.loads((prior_job/'receipt.json').read_text())
        returncode=receipt['exit_code']
        output=prior
        telemetry_path=prior_job/'telemetry.csv'
    else:
        with (work/(label+'.log')).open('x') as log:
            result=subprocess.run(command,cwd=lab,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max_seconds+210)
        returncode=result.returncode
        telemetry_path=lab/'benchmarks/results/training_perf'/('e4b-'+label+'-20261107-v2')/'telemetry.csv'
    queue=subprocess.run([python,str(root/'benchmarks/training_perf/gpu_queue.py'),'status'],capture_output=True,text=True,timeout=30)
    row=dict(name=label,microbatch=microbatch,returncode=returncode,output=str(output),
        telemetry=str(telemetry_path),queue_completion=queue.stdout)
    manifest=json.loads((output/'manifest.json').read_text()) if (output/'manifest.json').exists() else {}
    row.update(status=manifest.get('status'),steps=manifest.get('optimizer_steps'),
        masked_loss_gate=manifest.get('masked_loss_gate'),validation_final=manifest.get('validation_final'),
        checkpoint=manifest.get('checkpoint'),source_sha256=manifest.get('source_sha256'))
    if returncode==0 and (output/'events.jsonl').exists():
        events=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
        updates=[r for r in events if r['event']=='optimizer_step']
        if len(updates)>5:
            from e4b_sft_mfu import interval_work
            row['postwarmup']=interval_work(events,updates[5]['host_begin'],updates[-1]['host_end'])
    status['profiles'].append(row)
    save()
    return row


def compare(control,candidate):
    from safetensors.torch import load_file
    a=load_file(str(Path(control['checkpoint'])/'adapter/adapter_model.safetensors'),device='cpu')
    b=load_file(str(Path(candidate['checkpoint'])/'adapter/adapter_model.safetensors'),device='cpu')
    assert a.keys()==b.keys()
    difference=reference=maximum=0.
    for key in a:
        maximum=max(maximum,float((a[key].float()-b[key].float()).abs().max()))
        if '.lora_B.' in key:
            difference+=float((a[key].double()-b[key].double()).square().sum())
            reference+=float(a[key].double().square().sum())
    if reference<=0:raise ValueError('zero learned LoRA_B reference')
    relative=(difference/reference)**.5
    delta=candidate['validation_final']['nll']-control['validation_final']['nll']
    return dict(lora_B_relative_l2=relative,max_adapter_absolute=maximum,validation_nll_delta=delta,
        passed=relative<=.05 and delta<=.01,
        scope='Same32 real optimizer updates and held-out four-window diagnostic; not broad task accuracy or long-run equivalence.')


sys.path.insert(0,str(source))
save()
try:
    baseline=launch('batch-m1',1,32,600)
    if baseline['returncode'] or baseline['steps']!=32:
        raise RuntimeError('Original microbatch1 qualification did not complete32updates')
    baseline['numerical_comparison']=dict(passed=True,scope='Original qualified batch arithmetic control')
    for microbatch in (2,4):
        if time.monotonic()-started>2000:break
        candidate=launch('batch-m'+str(microbatch),microbatch,32,600)
        if not candidate['returncode'] and candidate['steps']==32:
            candidate['numerical_comparison']=compare(baseline,candidate)
        else:candidate['numerical_comparison']=dict(passed=False,scope='Run failed or did not reach matched32updates')
        save()
    eligible=[r for r in status['profiles'] if r.get('numerical_comparison',{}).get('passed')]
    from e4b_sft_mfu import readout
    for winner in sorted(eligible,key=lambda r:r['postwarmup']['processed_tokens_per_second'],reverse=True):
        status['selection']='Fastest matched32-update candidate passing numerical diagnostics and a successful covered600-second continuation; global batch, masks, optimizer and dataset unchanged.'
        save()
        sustained=launch('batch-sustained-m'+str(winner['microbatch']),winner['microbatch'],384,1200,resume=winner['checkpoint'])
        manifest=json.loads((Path(sustained['output'])/'manifest.json').read_text())
        valid=(sustained['returncode']==0 and sustained['status'] in ('bounded_stop','wall_budget_exhausted')
            and sustained['source_sha256']==status['source_sha256']['e4b_compaction_lora.py']
            and manifest.get('resumed_from')==winner['checkpoint'] and sustained['steps']>32
            and sustained.get('validation_final') is not None)
        if not valid:
            sustained['sustained_qualification']=dict(passed=False,reason='Child exit, terminal manifest, source or resume identity failed')
            save()
            continue
        measurement=readout(Path(sustained['output']),Path(sustained['telemetry']))
        complete=(measurement['status']=='complete' and measurement['sustained_seconds']==600
            and len(measurement['minutes'])==10 and measurement['telemetry']['coverage']
            and measurement['telemetry']['board_energy_j'] is not None)
        sustained['sustained_qualification']=dict(passed=complete)
        if not complete:
            save()
            continue
        (work/'sustained600.json').write_text(json.dumps(measurement,indent=2)+'\n')
        status.update(status='complete',phase='complete',selected_microbatch=winner['microbatch'],
            sustained_qualification_passed=True,sustained_measurement=str(work/'sustained600.json'),
            target_45_percent_met=measurement['target_45_percent_met'])
        break
    else:raise RuntimeError('No numerically qualified layout completed a covered600-second continuation')
except BaseException as error:
    status.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    raise
finally:save()
