import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
snapshot=state/'training-qualification-sources-v5'
output=state/'training-qualification-v5'

def save(path,value):path.write_text(json.dumps(value,indent=2,default=str)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
if '--worker' in sys.argv:
    report=dict(status='running',decision='Qualify all-text near32K capacity and actual adapter/optimizer/RNG continuation before the authorized three-epoch rank32 cycle.',
        tolerances=dict(adapter_atol=1e-7,adapter_rtol=1e-5,optimizer_atol=1e-7,optimizer_rtol=1e-5),stages=[])
    started=time.monotonic()
    def run(name,command):
        with (output/(name+'.log')).open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1000)
        report['stages'].append(dict(name=name,command=command,returncode=result.returncode))
        save(output/'report.json',report)
        if result.returncode:raise RuntimeError(name+' failed')
    try:
        run('capacity32k',[sys.executable,str(snapshot/'capacity.py'),str(output/'capacity32k'),str(state/'e4b-summary-full-v10/replay')])
        common=[sys.executable,str(snapshot/'e4b_compaction_lora.py'),'--data',str(output/'fixture'),
            '--effective-batch','4','--epochs','3','--microbatch','1','--padded-tokens','32768','--max-steps','2',
            '--max-seconds','900','--validation-windows','4','--checkpoint-steps','1','--full-validation','--validation-interval','1']
        run('control',common+['--output',str(output/'control')])
        run('split-a',common+['--output',str(output/'split-a'),'--stop-after-steps','1'])
        run('split-b',common+['--output',str(output/'split-b'),'--resume',str(output/'split-a/step-000001')])
        import torch
        from safetensors.torch import load_file
        maxima=dict(adapter_max_absolute=0.,optimizer_max_absolute=0.)
        def compare(left,right,kind,path='root'):
            if isinstance(left,torch.Tensor):
                assert isinstance(right,torch.Tensor) and left.shape==right.shape and left.dtype==right.dtype,path
                if left.is_floating_point():
                    difference=(left.double()-right.double()).abs().max().item() if left.numel() else 0.
                    maxima[kind+'_max_absolute']=max(maxima[kind+'_max_absolute'],difference)
                    torch.testing.assert_close(left,right,atol=1e-7,rtol=1e-5,msg=lambda message:path+': '+message)
                else:assert torch.equal(left,right),path
            elif isinstance(left,dict):
                assert left.keys()==right.keys(),path
                for key in left:compare(left[key],right[key],kind,path+'/'+str(key))
            elif isinstance(left,(list,tuple)):
                assert type(left)==type(right) and len(left)==len(right),path
                for i,(a,b) in enumerate(zip(left,right)):compare(a,b,kind,path+'/'+str(i))
            else:assert left==right,(path,left,right)
        control=output/'control/step-000002';resumed=output/'split-b/step-000002'
        compare(load_file(str(control/'adapter/adapter_model.safetensors')),load_file(str(resumed/'adapter/adapter_model.safetensors')),'adapter')
        left=torch.load(control/'state.pt',map_location='cpu',weights_only=False)
        right=torch.load(resumed/'state.pt',map_location='cpu',weights_only=False)
        compare(left,right,'optimizer')
        report.update(status='complete',comparison=maxima,steps=left['step'])
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        save(output/'report.json',report)
    raise SystemExit(0)
snapshot.mkdir(exist_ok=False);output.mkdir(exist_ok=False)
trainer_source=Path(sys.argv[sys.argv.index('--trainer-source')+1]) if '--trainer-source' in sys.argv else root/'benchmarks/training_perf/e4b_compaction_lora.py'
shutil.copyfile(trainer_source,snapshot/'e4b_compaction_lora.py')
capacity_source=Path(sys.argv[sys.argv.index('--capacity-source')+1]) if '--capacity-source' in sys.argv else Path('/tmp/e4b_qualify_packed_training.py')
shutil.copyfile(capacity_source,snapshot/'capacity.py')
shutil.copyfile(__file__,snapshot/'controller.py')
for split in ('train','validation'):
    destination=output/'fixture'/split;destination.mkdir(parents=True)
    candidates=sorted((state/'e4b-summary-full-v10/screen'/split).glob('*.json'))
    candidates=[p for p in candidates if json.loads(p.read_text())['status']=='complete'][:4]
    assert len(candidates)==4
    for receipt in candidates:
        for path in [receipt,receipt.with_suffix('.jsonl.gz')]:shutil.copyfile(path,destination/path.name)
queue=[sys.executable,str(root/'benchmarks/training_perf/gpu_queue.py'),'status']
env=dict(os.environ,PYTHONPATH=str(state/'tensorboard-deps')+':'+str(state/'deps')+':/alex/gemma_swe_artifacts/e4b_distillation_20261106/deps',
    HF_HUB_OFFLINE='1',HF_HOME=str(state/'hf-cache'),UNSLOTH_COMPILE_LOCATION=str(state/'unsloth-cache'),
    TOKENIZERS_PARALLELISM='false',UNSLOTH_DISABLE_STATISTICS='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',UV_CACHE_DIR=str(state/'uv-cache'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
command=[sys.executable,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-alltext-capacity-resume-v5',
    '--gpus','5','--timeout','1200','--',sys.executable,str(snapshot/'controller.py'),'--worker']
receipt=dict(cost_bound='One exclusive5090,8CPU/128GiB,1200s; three genuine capacity backwards and4total optimizer updates across matched uninterrupted/interrupted/resumed2-step screens.',
    source_sha256={p.name:sha(p) for p in snapshot.glob('*.py')},command=command,queue_admission=subprocess.check_output(queue,text=True))
try:
    with (state/'training-qualification-controller-v5.log').open('w') as log:
        result=subprocess.run(command,cwd=lab,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1260)
    receipt['returncode']=result.returncode
finally:
    receipt['queue_completion']=subprocess.check_output(queue,text=True)
    save(state/'training-qualification-controller-v5.json',receipt)
print(json.dumps({k:v for k,v in receipt.items() if k!='source_sha256'}),flush=True)

raise SystemExit(receipt.get('returncode', 1))
