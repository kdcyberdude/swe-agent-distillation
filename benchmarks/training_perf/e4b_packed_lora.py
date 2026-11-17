"""Original-CT E4B packed SFT, with GPU equivalence gates before any update."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
import signal
import time

from packed_compaction import PackedDataset, labels_for, sha
from e4b_compaction_lora import BASE, TARGETS, collate, evaluate, validation_sample


def original_views(data):
    return [dict(segment_id=i, target_index=j, source=s['source'], axes=s['axes'],
                 kind=t['kind'], summary_number=t['summary_number'],
                 target_turn_index=t['target_turn_index'], token_count=t['end'],
                 loss_start=t['start'], target_tokens=t['end']-t['start'])
            for i, s in enumerate(data.segments) for j, t in enumerate(s['targets'])]


def view_row(data, view):
    return dict(view, input_ids=data.segment(view['segment_id'])['input_ids'][:view['token_count']])


def batch_inputs(segments, device):
    import torch
    ids, labels, positions, cumulative = [], [], [], [0]
    for segment in segments:
        ids.extend(segment['input_ids'])
        labels.extend(labels_for(segment))
        positions.extend(range(len(segment['input_ids'])))
        cumulative.append(len(ids))
    if not 0 < len(ids) <= 32768:
        raise ValueError('invalid packed context length')
    lengths = [b-a for a, b in zip(cumulative, cumulative[1:])]
    cu = torch.tensor(cumulative, dtype=torch.int32, device=device)
    tensors = dict(input_ids=torch.tensor([ids], device=device), labels=torch.tensor([labels], device=device),
                   position_ids=torch.tensor([positions], device=device), attention_mask=None,
                   cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max(lengths),
                   max_length_k=max(lengths), use_cache=False)
    counts = dict(input_tokens=len(ids), target_tokens=sum(s['target_tokens'] for s in segments),
                  original_windows=sum(len(s['targets']) for s in segments), segments=len(segments))
    return tensors, counts


def select_gate_segments(data):
    actors = [i for i, s in enumerate(data.segments) if 1 < len(s['targets']) <= 8
              and s['token_count'] <= 8192 and s['targets'][0]['kind'] == 'action']
    summaries = [i for i, s in enumerate(data.segments) if s['token_count'] <= 8192
                 and s['targets'][0]['kind'] == 'summary']
    if not actors or not summaries:
        raise ValueError('missing multi-decision/summary GPU qualification fixtures')
    return [data.segment(min(indexes, key=lambda i:data.segments[i]['token_count']))
            for indexes in (actors, summaries)]


def gpu_gate(model, data, pad):
    """Compare all adapter gradients at the actual nonzero warm-start state."""
    import torch
    segments = select_gate_segments(data)
    tensors, counts = batch_inputs(segments, 'cuda')
    parameters = [p for p in model.parameters() if p.requires_grad]
    model.train()
    model.zero_grad(set_to_none=True)
    reference_loss = 0.
    for segment in segments:
        for target in segment['targets']:
            row = dict(input_ids=segment['input_ids'][:target['end']], token_count=target['end'],
                       loss_start=target['start'], target_tokens=target['end']-target['start'])
            loss = model(**collate([row], pad, 'cuda'), use_cache=False).loss
            weight = row['target_tokens']/counts['target_tokens']
            (loss*weight).backward()
            reference_loss += loss.item()*weight
    reference = [p.grad.detach().cpu().clone() if p.grad is not None else None for p in parameters]
    model.zero_grad(set_to_none=True)
    actual = model(**tensors).loss
    actual.backward()
    error = expected_square = actual_square = dot = 0.
    for expected, parameter in zip(reference, parameters):
        if (expected is None) != (parameter.grad is None):
            raise ValueError('packed gradient presence differs from original views')
        if expected is None:
            continue
        a, b = expected.double(), parameter.grad.detach().cpu().double()
        error += (a-b).square().sum().item()
        expected_square += a.square().sum().item()
        actual_square += b.square().sum().item()
        dot += (a*b).sum().item()
    report = dict(reference_nll=reference_loss, packed_nll=actual.item(),
        gradient_relative_l2=math.sqrt(error/max(expected_square, 1e-30)),
        gradient_cosine=dot/math.sqrt(max(expected_square*actual_square, 1e-30)),
        tolerances=dict(nll_absolute=.01, gradient_relative_l2=.05, gradient_cosine=.999))
    if (not all(math.isfinite(report[k]) for k in ['reference_nll','packed_nll','gradient_relative_l2','gradient_cosine'])
        or abs(actual.item()-reference_loss) > .01 or report['gradient_relative_l2'] > .05
        or report['gradient_cosine'] < .999):
        raise ValueError('packed GPU gradient gate failed: '+json.dumps(report))
    model.zero_grad(set_to_none=True)
    del reference
    model.eval()
    with torch.inference_mode():
        second_only = dict(tensors, labels=tensors['labels'].clone())
        boundary = len(segments[0]['input_ids'])
        second_only['labels'][:, :boundary] = -100
        baseline = model(**second_only).loss.item()
        changed = dict(second_only, input_ids=second_only['input_ids'].clone())
        changed['input_ids'][:, :boundary] = 4
        report['cross_segment_nll_change'] = abs(model(**changed).loss.item()-baseline)
        first_only = dict(tensors, labels=torch.full_like(tensors['labels'], -100))
        first = segments[0]['targets'][0]
        first_only['labels'][:, first['start']:first['end']] = tensors['labels'][:, first['start']:first['end']]
        baseline = model(**first_only).loss.item()
        changed = dict(first_only, input_ids=first_only['input_ids'].clone())
        changed['input_ids'][:, first['end']:boundary] = 4
        report['future_token_nll_change'] = abs(model(**changed).loss.item()-baseline)
    if report['cross_segment_nll_change'] != 0 or report['future_token_nll_change'] != 0:
        raise ValueError('packed causal/sequence isolation failed: '+json.dumps(report))
    model.train()
    capacities = []
    indexes = {max(range(len(data)), key=lambda i:data.packs[i][key]) for key in ['token_count','target_tokens']}
    for index in sorted(indexes):
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        loss = model(**data.torch_inputs(index, 'cuda')).loss
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise ValueError('nonfinite packed capacity fixture')
        capacities.append(dict(pack=index, tokens=data.packs[index]['token_count'],
                               targets=data.packs[index]['target_tokens'],
                               peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    model.zero_grad(set_to_none=True)
    return dict(report, status='passed', capacity=capacities,
                scope='Native-vs-packed BF16 all-adapter gradient, causal isolation and actual capacity; not final training quality')


def check_files(root, hashes):
    for relative, expected in hashes.items():
        if sha(Path(root)/relative) != expected:
            raise ValueError('file hash changed: '+relative)


def load_adapter(model, checkpoint):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    check_files(checkpoint, json.loads((checkpoint/'sha256.json').read_text()))
    result = set_peft_model_state_dict(model, load_file(str(checkpoint/'adapter/adapter_model.safetensors')))
    if result.unexpected_keys or any('.lora_' in name for name in result.missing_keys):
        raise ValueError('checkpoint adapter keys differ from the learner')


def run(args):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    from unsloth import FastModel
    import torch
    import bitsandbytes as bnb
    from torch.utils.tensorboard import SummaryWriter
    from e4b_sft_kernels import install, sparse_saved_work, verify_checkpoint_owner
    from e4b_sft_mfu import training_work

    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-') or torch.cuda.device_count() != 1:
        raise ValueError('requires one exclusively leased GPU UUID')
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(3407)
    manifest = json.loads((args.data/'manifest.json').read_text())
    if manifest['status'] != 'cpu_verified' or manifest['max_tokens'] != 32768:
        raise ValueError('packed dataset is not verified')
    check_files(args.data, manifest['file_sha256'])
    original = Path(manifest['source'])
    if sha(original/'training-admission.json') != manifest['source_admission_sha256']:
        raise ValueError('original dataset admission changed')
    admission = json.loads((original/'training-admission.json').read_text())
    check_files(args.warm_start, json.loads((args.warm_start/'sha256.json').read_text()))
    adapter_config=json.loads((args.warm_start/'adapter/adapter_config.json').read_text())
    if adapter_config['r']!=32 or adapter_config['lora_alpha']!=32:
        raise ValueError('warm-start adapter rank/alpha differs')
    prior_manifest=json.loads((args.warm_start.parent/'manifest.json').read_text())
    if prior_manifest['base_config_sha256']!=sha(BASE/'config.json'):
        raise ValueError('warm-start base model config differs')
    old_state = torch.load(args.warm_start/'state.pt', map_location='cpu', weights_only=False)
    if (old_state['input_sha256'] != admission['input_sha256'] or old_state['recipe']['rank'] != 32
        or old_state['recipe']['quantization'] != 'exact published compressed-tensors INT4; no NF4 requantization'):
        raise ValueError('warm-start checkpoint belongs to another data/model recipe')
    warm_counters = old_state['counters']
    del old_state
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source_hashes = {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    recipe = dict(rank=32,alpha=32,lr=2e-5,optimizer='AdamW8bit',weight_decay=.001,
                  clip_norm=1.,warmup_steps=5,epochs=args.epochs,microbatch='one actual <=32768-token pack',
                  kernel_backend='native-sparse-mlp',attention='flex_attention',
                  initialization='learned LoRA weights; fresh optimizer/scheduler; two additional packed epochs')
    state = dict(status='initializing',optimizer_steps=0,recipe=recipe,source_sha256=source_hashes,
                 data_manifest_sha256=sha(args.data/'manifest.json'),warm_start=str(args.warm_start),
                 tensorboard_dir=str(args.tensorboard_dir),
                 warm_start_counters=warm_counters,input_tokens=0,target_tokens=0,completed_windows=0)
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    with ExitStack() as stack:
        writer = stack.enter_context(SummaryWriter(str(args.tensorboard_dir),flush_secs=10))
        def emit(event, **fields):
            state['elapsed_seconds'] = time.monotonic()-started
            with (args.output/'events.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(event=event,step=state['optimizer_steps'],**fields))+'\n')
            temporary=args.output/'manifest.json.tmp'
            temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(args.output/'manifest.json')
            print(json.dumps(dict(event=event,step=state['optimizer_steps'],**fields)),flush=True)
        train = stack.enter_context(PackedDataset(args.data,'train'))
        validation = stack.enter_context(PackedDataset(args.data,'validation'))
        emit('loading')
        model, processor = FastModel.from_pretrained(str(BASE),max_seq_length=32768,load_in_4bit=True,
            dtype=torch.bfloat16,full_finetuning=False,local_files_only=True,attn_implementation='flex_attention')
        if (not any(getattr(m,'_unsloth_int4_packed_linear',False) for m in model.modules())
            or any(type(m).__name__=='Linear4bit' for m in model.modules())):
            raise ValueError('exact packed original-CT base required; NF4 refused')
        model=FastModel.get_peft_model(model,r=32,lora_alpha=32,target_modules=TARGETS,
            finetune_vision_layers=False,finetune_language_layers=True,finetune_attention_modules=True,
            finetune_mlp_modules=True,use_gradient_checkpointing='unsloth',lora_dropout=0.,bias='none',
            random_state=3407,temporary_location=str(args.output/'offload'))
        load_adapter(model,args.resume or args.warm_start)
        kernels, kernel_report, _ = install(model,'native-sparse-mlp')
        stack.enter_context(kernels)
        if any(p.requires_grad != ('.lora_' in name) for name,p in model.named_parameters()):
            raise ValueError('only adapter parameters may be trainable')
        parameters=[p for p in model.parameters() if p.requires_grad]
        tokenizer=getattr(processor,'tokenizer',processor)
        pad=tokenizer.pad_token_id
        if pad is None:
            raise ValueError('missing pad token')
        def gate_timeout(signum, frame):
            raise TimeoutError('Packed GPU qualification exceeded its one-hour bound')
        signal.signal(signal.SIGALRM,gate_timeout)
        signal.alarm(3600)
        try:
            state['gpu_gate']=gpu_gate(model,train,pad)
        finally:
            signal.alarm(0)
        emit('gpu_gate',**state['gpu_gate'])
        optimizer=bnb.optim.AdamW8bit(parameters,lr=2e-5,weight_decay=.001)
        order=[]
        for epoch in range(args.epochs):
            indexes=list(range(len(train)));random.Random(3407+epoch).shuffle(indexes)
            order.extend((epoch+1,i) for i in indexes)
        initial_step=0
        if args.resume:
            saved=torch.load(args.resume/'state.pt',map_location='cpu',weights_only=False)
            if (saved['recipe']!=recipe or saved['source_sha256']!=source_hashes
                or saved['data_manifest_sha256']!=state['data_manifest_sha256']):
                raise ValueError('packed resume source, data or recipe differs')
            optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
            initial_step=saved['step'];state.update(saved['counters'])
        panel=validation_sample(original_views(validation),64)
        def panel_metrics():
            return evaluate(model,[view_row(validation,v) for v in panel],pad)
        def full_metrics():
            model.eval();total=targets=0
            with torch.inference_mode():
                for i,pack in enumerate(validation.packs):
                    loss=model(**validation.torch_inputs(i,'cuda')).loss
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite full validation')
                    total+=loss.item()*pack['target_tokens'];targets+=pack['target_tokens']
            model.train()
            return dict(nll=total/targets,target_tokens=targets,packs=len(validation))
        def validate(kind, metrics):
            writer.add_scalar('validation/'+kind+'/nll',metrics['nll'],state['optimizer_steps'])
            if 'task_mean_nll' in metrics:
                writer.add_scalar('validation/'+kind+'/task_mean_nll',metrics['task_mean_nll'],state['optimizer_steps'])
            for key,value in metrics.get('groups',{}).items():
                writer.add_scalar('validation/'+kind+'/'+key+'/nll',value['nll'],state['optimizer_steps'])
            writer.flush();emit('validation_'+kind,**metrics)
        def checkpoint(step):
            destination=args.output/('step-%06d'%step);destination.mkdir()
            model.save_pretrained(destination/'adapter',safe_serialization=True)
            torch.save(dict(step=step,optimizer=optimizer.state_dict(),recipe=recipe,source_sha256=source_hashes,
                data_manifest_sha256=state['data_manifest_sha256'],torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                counters={k:state[k] for k in ['optimizer_steps','input_tokens','target_tokens','completed_windows']}),destination/'state.pt')
            (destination/'sha256.json').write_text(json.dumps({str(p.relative_to(destination)):sha(p)
                for p in destination.rglob('*') if p.is_file()},indent=2)+'\n')
            state['checkpoint']=str(destination);emit('checkpoint',path=str(destination))
        writer.add_text('run/recipe',json.dumps(recipe,indent=2),0)
        validate('panel',panel_metrics());validate('full',full_metrics())
        state['status']='running';emit('training_started')
        config=json.loads((BASE/'config.json').read_text())
        for step in range(initial_step,len(order)):
            if stopping or time.monotonic()-started>=args.max_seconds:break
            epoch,index=order[step]
            segments=[train.segment(i) for i in train.packs[index]['segments']]
            tensors,counts=batch_inputs(segments,'cuda')
            optimizer.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
            lr=2e-5*min((step+1)/5,1.)*(max(0.,(len(order)-step)/max(1,len(order)-5)) if step>=5 else 1.)
            for group in optimizer.param_groups:group['lr']=lr
            torch.cuda.synchronize();begin=time.monotonic();saved=sparse_saved_work(kernel_report)
            loss=model(**tensors).loss
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
            loss.backward();verify_checkpoint_owner(model)
            norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True).item()
            if norm<=0:raise FloatingPointError('zero adapter gradients')
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in parameters):raise FloatingPointError('nonfinite adapter')
            torch.cuda.synchronize();end=time.monotonic()
            state['optimizer_steps']=step+1
            for key in ['input_tokens','target_tokens']:state[key]+=counts[key]
            state['completed_windows']+=counts['original_windows']
            work=sum(training_work(config,s['token_count'],s['target_tokens'],sum(p.numel() for p in parameters))['total'] for s in segments)
            fields=dict(loss=loss.item(),grad_norm=norm,lr=lr,epoch=(step+1)/len(train),elapsed=end-begin,
                host_begin=begin,host_end=end,input_tokens=counts['input_tokens'],target_tokens=counts['target_tokens'],
                useful_matrix_flops=work-(sparse_saved_work(kernel_report)-saved),dense_reference_matrix_flops=work,
                peak_allocated=torch.cuda.max_memory_allocated())
            for key in ['loss','grad_norm','lr','epoch']:writer.add_scalar('train/'+key,fields[key],step+1)
            writer.add_scalar('train/processed_tokens_per_second',counts['input_tokens']/(end-begin),step+1)
            emit('optimizer_step',**fields)
            boundary=(step+1)%len(train)==0
            if (step+1)%128==0 or boundary:checkpoint(step+1)
            if boundary:validate('full',full_metrics())
            if (step+1)%128==0:validate('panel',panel_metrics())
        if state.get('checkpoint')!=str(args.output/('step-%06d'%state['optimizer_steps'])):
            checkpoint(state['optimizer_steps'])
        state['status']='complete' if state['optimizer_steps']==len(order) else 'interrupted'
        emit(state['status'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['data','output','warm-start','tensorboard-dir']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--max-seconds',type=int,default=1209600)
    args=parser.parse_args()
    if args.epochs!=2 or args.max_seconds<=0:parser.error('requires two epochs and a positive wall limit')
    try:
        run(args)
    except BaseException as error:
        path=args.output/'manifest.json'
        if path.exists():
            state=json.loads(path.read_text())
            state.update(status='failed',error=type(error).__name__+': '+str(error))
            path.write_text(json.dumps(state,indent=2)+'\n')
        raise


if __name__=='__main__':main()
