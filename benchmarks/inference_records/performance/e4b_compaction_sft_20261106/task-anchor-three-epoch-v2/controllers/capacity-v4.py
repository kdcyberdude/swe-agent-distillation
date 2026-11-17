import hashlib,json,os
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).parent))
import e4b_compaction_lora as trainer
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from unsloth import FastModel
import torch
torch.use_deterministic_algorithms(True)

output=Path(sys.argv[1]);output.mkdir(exist_ok=False)
source=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106/windows-v2/train.jsonl')
report=dict(status='running',source=str(source),source_sha256=trainer.sha(source),
    worker_sha256=trainer.sha(__file__),trainer_sha256=trainer.sha(trainer.__file__),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
    scope='One genuine retained external near32K prefix, all-text rank32 backward, no optimizer update or task-accuracy claim.',
    tolerances=dict(loss='finite',gradient_norm='finite and strictly positive'))
started=time.monotonic()
try:
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and torch.cuda.device_count()==1
    longest=None
    for line in source.open():
        row=json.loads(line)
        if longest is None or row['token_count']>longest['token_count']:longest=row
    assert longest['token_count']>=32700 and longest['token_count']<=32768
    examples={'retained_near32k':longest}
    current,hashes=trainer.load_rows(Path(sys.argv[2]),'train')
    examples['current_longest']=max(current,key=lambda row:row['token_count'])
    examples['current_largest_target']=max(current,key=lambda row:row['target_tokens'])
    del current
    report['current_input_sha256']=hashes
    report['cases']=[]
    model,processor=FastModel.from_pretrained(str(trainer.BASE),max_seq_length=32768,load_in_4bit=True,dtype=torch.bfloat16,
        full_finetuning=False,local_files_only=True)
    report['packed_modules']=sum(bool(getattr(m,'_unsloth_int4_packed_linear',False)) for m in model.modules())
    assert report['packed_modules']>0 and not any(type(m).__name__=='Linear4bit' for m in model.modules())
    model=FastModel.get_peft_model(model,r=32,lora_alpha=32,target_modules=trainer.TARGETS,finetune_vision_layers=False,
        finetune_language_layers=True,finetune_attention_modules=True,finetune_mlp_modules=True,use_gradient_checkpointing='unsloth',
        lora_dropout=0.,bias='none',random_state=3407,temporary_location=str(output/'offload'))
    params=[p for p in model.parameters() if p.requires_grad]
    report['trainable_parameters']=sum(p.numel() for p in params)
    assert report['trainable_parameters']==69763072
    model.train();model.zero_grad(set_to_none=True)
    tokenizer=getattr(processor,'tokenizer',processor)
    for name,row in examples.items():
        (output/(name+'-input.json')).write_text(json.dumps(row)+'\n')
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats();began=time.monotonic()
        loss=trainer.backward_batch(model,[row],tokenizer.pad_token_id,'cuda',1,32768)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        assert norm>0 and all(p.grad is None for p in model.parameters() if not p.requires_grad)
        torch.cuda.synchronize()
        report['cases'].append(dict(name=name,token_count=row['token_count'],target_tokens=row['target_tokens'],source=row['source'],
            loss=loss,gradient_norm=norm,backward_seconds=time.monotonic()-began,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
    report['status']='complete'
except BaseException as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}')
    raise
finally:
    report['elapsed_seconds']=time.monotonic()-started
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
