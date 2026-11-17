"""Unsloth LoRA on exact packed E4B weights and causal ADK summary/action windows.

Launch only through the UUID lease wrapper. This worker never executes tools or
loads protected evaluation tasks. Published source success is not task accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import signal
import time

BASE = Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct')
SERIALIZATION = 'adk-compaction-native-v5'
TARGETS = r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_rows(root, split):
    rows, provenance = [], {}
    directories = [root] if (root/split).exists() else sorted(root.glob('shard-*'))
    receipts = [p for directory in directories for p in sorted((directory/split).glob('*.json'))]
    seen, seen_tasks = set(), set()
    for receipt in receipts:
        result = json.loads(receipt.read_text())
        if result['status'] != 'complete':
            continue
        if result['episode_sha256'] in seen:
            raise ValueError('duplicate completed episode across replay shards')
        seen.add(result['episode_sha256'])
        source = receipt.with_suffix('.jsonl.gz')
        if not source.is_file():
            raise ValueError('missing completed replay evidence')
        provenance[str(source.relative_to(root))] = sha(source)
        identity = None
        with gzip.open(source, 'rt') as stream:
            for line in stream:
                raw = json.loads(line)
                ids, start = raw['input_ids'], raw['loss_start']
                if (raw['serialization_version'] != SERIALIZATION or type(start) is not int
                    or type(raw['token_count']) is not int or type(raw['target_tokens']) is not int
                    or not 0 < start < len(ids) <= 32768
                    or raw['target_tokens'] != len(ids)-start or raw['token_count'] != len(ids)
                    or raw['history_messages_dropped'] != 0
                    or raw['source']['protocol_conversion_version'] != 'mini-bash-to-adk-v5'
                    or raw['source']['verification'] != 'publisher_resolved_not_locally_replayed'
                    or raw['source']['resolved'] is not True
                    or raw['kind'] not in {'action', 'summary'}
                    or not all(type(i) is int and i >= 0 for i in ids)):
                    raise ValueError('invalid compacted training row')
                mask = [-100] * start + ids[start:]
                if raw['kind']=='action':
                    context = raw.get('actor_context') or {}
                    if (context.get('original_task_retained') is not True
                        or context.get('latest_summary_retained') is not bool(raw['summary_number'])):
                        raise ValueError('unverified actor task/summary context')
                digest = hashlib.sha256(json.dumps(mask, separators=(',', ':')).encode()).hexdigest()
                if digest != raw['label_mask_sha256']:
                    raise ValueError('label mask hash mismatch')
                task = raw['source']['repo'].casefold(),raw['source']['instance_id'].casefold()
                if identity is None:
                    if task in seen_tasks:
                        raise ValueError('duplicate task across replay episodes')
                    identity = task
                    seen_tasks.add(task)
                elif task != identity:
                    raise ValueError('task changed inside replay evidence')
                selected = {k:raw[k] for k in ('input_ids','loss_start','token_count','target_tokens',
                                              'source','kind','axes','summary_number')}
                selected['target_turn_index'] = raw.get('target_turn_index')
                rows.append(selected)
    if not rows:
        raise ValueError('no completed replay windows for ' + split)
    return rows, provenance


def cohorts(root):
    train, train_hashes = load_rows(root, 'train')
    validation, validation_hashes = load_rows(root, 'validation')
    for key in ('repo', 'instance_id'):
        identities = [{row['source'][key].casefold().removesuffix('.git').strip('/') for row in rows}
                      for rows in (train, validation)]
        if identities[0] & identities[1]:
            raise ValueError('train/validation ' + key + ' overlap')
    return train, validation, dict(train=train_hashes, validation=validation_hashes)


def microbatches(rows, max_sequences, padded_tokens):
    """Right-padding within a token budget; each row remains a separate context."""
    batch, longest = [], 0
    for row in rows:
        length = row['token_count']
        if batch and (len(batch) >= max_sequences or max(longest, length)*(len(batch)+1) > padded_tokens):
            yield batch
            batch, longest = [], 0
        batch.append(row)
        longest = max(longest, length)
    if batch:
        yield batch


def labels_for(row):
    return [-100] * row['loss_start'] + row['input_ids'][row['loss_start']:]


def epoch_batches(rows, batch_size, epochs, seed=3407):
    batches = []
    for epoch in range(epochs):
        order = list(range(len(rows)))
        random.Random(seed+epoch).shuffle(order)
        order = [i for start in range(0,len(order),128)
                 for i in sorted(order[start:start+128],key=lambda i:rows[i]['token_count'])]
        batches.extend((epoch+1,order[start:start+batch_size]) for start in range(0,len(order),batch_size))
    return batches


def tensorboard_event(writer, event, step, fields):
    if event=='optimizer_step':
        for key in ('loss','grad_norm','lr','epoch'):
            writer.add_scalar('train/'+key,fields[key],step)
        writer.add_scalar('train/processed_tokens_per_second',fields['input_tokens']/fields['elapsed'],step)
        writer.add_scalar('train/supervised_tokens',fields['target_tokens'],step)
        writer.add_scalar('gpu/peak_allocated_gib',fields['peak_allocated']/2**30,step)
    elif event.startswith('validation_'):
        for key in ('nll','task_mean_nll'):
            writer.add_scalar('validation/'+key,fields[key],step)
        for key, group in fields['groups'].items():
            writer.add_scalar('validation/'+key+'/nll',group['nll'],step)
        writer.flush()


def validation_sample(rows, count):
    ranked = sorted(range(len(rows)),key=lambda i:hashlib.sha256(json.dumps([
        rows[i]['source']['record_id'],rows[i]['kind'],rows[i]['summary_number'],
        rows[i]['target_turn_index']]).encode()).hexdigest())
    selected, tasks, strata = [],set(),set()
    for i in ranked:
        row = rows[i]
        task = row['source']['repo'],row['source']['instance_id']
        stratum = row.get('axes',{}).get('family','general_repair'),row['kind']
        if task not in tasks and stratum not in strata:
            selected.append(i)
            tasks.add(task)
            strata.add(stratum)
    for i in ranked:
        key = rows[i]['source']['repo'],rows[i]['source']['instance_id']
        if key not in tasks:
            tasks.add(key)
            selected.append(i)
    used = set(selected)
    selected.extend(i for i in ranked if i not in used)
    return [rows[i] for i in selected[:count]]


def collate(rows, pad, device):
    import torch
    length = max(row['token_count'] for row in rows)
    return dict(input_ids=torch.tensor([r['input_ids']+[pad]*(length-r['token_count']) for r in rows], device=device),
                labels=torch.tensor([labels_for(r)+[-100]*(length-r['token_count']) for r in rows], device=device),
                attention_mask=torch.tensor([[1]*r['token_count']+[0]*(length-r['token_count']) for r in rows], device=device))


def backward_batch(model, rows, pad, device, microbatch, padded_tokens):
    import torch
    targets = sum(r['target_tokens'] for r in rows)
    total = 0.
    for batch in microbatches(rows,microbatch,padded_tokens):
        count = sum(r['target_tokens'] for r in batch)
        tensors=collate(batch,pad,device)
        if getattr(model,'_e4b_tail_queries',False):
            from e4b_tail_queries import query_start
            tensors['e4b_tail_query_start']=query_start(tensors['labels'],tensors['attention_mask'])
        loss = model(**tensors,use_cache=False).loss
        from e4b_sft_kernels import verify_checkpoint_owner
        verify_checkpoint_owner(model)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite training loss')
        (loss * (count/targets)).backward()
        total += loss.detach().item()*count
    return total/targets


def evaluate(model, rows, pad, device='cuda'):
    import torch
    model.eval()
    total, targets = 0., 0
    groups, tasks = defaultdict(lambda: [0.,0,0,set()]),defaultdict(lambda: [0.,0])
    with torch.inference_mode():
        for row in rows:
            loss = model(**collate([row], pad, device), use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite validation loss')
            weighted = loss.item() * row['target_tokens']
            total += weighted
            targets += row['target_tokens']
            task = row['source']['repo'],row['source']['instance_id']
            tasks[task][0] += weighted
            tasks[task][1] += row['target_tokens']
            slices = ['kind:'+row['kind'],'family:'+row['axes']['family']]
            if row['kind']=='action':
                depth = row['summary_number']
                slices += ['memory:'+('post_compaction' if depth else 'pre_compaction'),
                           'depth:'+(str(depth) if depth<3 else '3+')]
            for key in slices:
                group = groups[key]
                group[0] += weighted
                group[1] += row['target_tokens']
                group[2] += 1
                group[3].add(task)
    model.train()
    return dict(nll=total/targets, target_tokens=targets, windows=len(rows),tasks=len(tasks),
                task_mean_nll=sum(loss/count for loss,count in tasks.values())/len(tasks),
                groups={key:dict(nll=loss/count,target_tokens=count,windows=windows,tasks=len(seen))
                        for key,(loss,count,windows,seen) in groups.items()})


def verify_masked_loss(model, row, pad):
    """Compare fused masked CE and gradients with FP64 CE on represented logits."""
    import torch
    probe = dict(row)
    probe['input_ids'] = row['input_ids'][:row['loss_start']+min(128,row['target_tokens'])]
    probe['token_count'] = len(probe['input_ids'])
    probe['target_tokens'] = probe['token_count']-probe['loss_start']
    parameters = [p for p in model.parameters() if p.requires_grad]
    model.train()
    model.zero_grad(set_to_none=True)
    actual = model(**collate([probe],pad,'cuda'),use_cache=False).loss
    actual.backward()
    grads = [p.grad.detach().cpu().clone() if p.grad is not None else None for p in parameters]
    actual_value = actual.item()
    model.zero_grad(set_to_none=True)
    ids = torch.tensor([probe['input_ids']],device='cuda')
    logits = model(input_ids=ids[:,:-1],logits_to_keep=probe['target_tokens'],use_cache=False).logits
    reference = torch.nn.functional.cross_entropy(logits.double().reshape(-1,logits.shape[-1]),
                                                  ids[:,probe['loss_start']:].reshape(-1))
    reference.backward()
    square_error, square_reference, square_actual, dot = 0.,0.,0.,0.
    for p,previous in zip(parameters,grads):
        if (previous is None) != (p.grad is None):
            raise ValueError('fused/reference gradient coverage differs')
        if previous is None:
            continue
        a,b = previous.double(),p.grad.detach().cpu().double()
        square_error += (a-b).square().sum().item()
        square_reference += b.square().sum().item()
        square_actual += a.square().sum().item()
        dot += (a*b).sum().item()
    result = dict(fused_nll=actual_value,fp64_ce_nll=reference.item(),
        gradient_relative_l2=(square_error/max(square_reference,1e-30))**.5,
        gradient_cosine=dot/max((square_actual*square_reference)**.5,1e-30),
        tolerances=dict(nll_absolute=.01,gradient_relative_l2=.05,gradient_cosine=.999),
        scope='Masked loss/gradient fusion on an external prefix; not a full-decoder FP64 proof.')
    model.zero_grad(set_to_none=True)
    if (not all(math.isfinite(result[k]) for k in ('fused_nll','fp64_ce_nll','gradient_relative_l2','gradient_cosine'))
        or abs(actual_value-reference.item())>.01 or result['gradient_relative_l2']>.05
        or result['gradient_cosine']<.999):
        raise ValueError('masked-loss numerical gate failed: '+json.dumps(result))
    return result


def run(args):
    from e4b_sft_mfu import training_work
    # Unsloth must initialize before transformers/peft.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    from unsloth import FastModel
    import torch
    torch.use_deterministic_algorithms(True)
    import bitsandbytes as bnb
    from torch.utils.tensorboard import SummaryWriter

    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-') or torch.cuda.device_count() != 1:
        raise ValueError('requires one exclusively launcher-assigned GPU UUID')
    args.output.mkdir(parents=True, exist_ok=False)
    tensorboard_dir = args.tensorboard_dir or args.output/'tensorboard'
    started = time.monotonic()
    state = dict(status='running', optimizer_steps=0, completed_windows=0, input_tokens=0, target_tokens=0,
                 serialization_version=SERIALIZATION, base=str(BASE), base_config_sha256=sha(BASE/'config.json'),
                 tensorboard_dir=str(tensorboard_dir),
                 source_sha256=sha(__file__), gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                 recipe=dict(rank=32, alpha=32, targets=TARGETS, lr=2e-5, weight_decay=.001,
                     optimizer='AdamW8bit', warmup_steps=5, scheduler='linear', clip_norm=1., seed=args.seed,
                     effective_batch=args.effective_batch, max_sequences=args.microbatch,
                     padded_token_budget=args.padded_tokens, epochs=args.epochs, max_context=32768, max_steps=args.max_steps,
                     validation_windows=args.validation_windows,validation_sampling='family-kind-task-first-v2',
                     validation_interval=args.validation_interval,full_validation=args.full_validation,
                     kernel_backend=args.kernel_backend,unbind_inputs=args.unbind_inputs,
                     kernel_source_sha256=sha(Path(__file__).with_name('e4b_sft_kernels.py')) if args.kernel_backend!='native' or args.unbind_inputs or args.tail_queries or args.tf32_adapters else None,
                     sparse_source_sha256=sha(Path(__file__).with_name('e4b_sparse_mlp.py')) if 'sparse' in args.kernel_backend else None,
                     tail_queries=args.tail_queries,tail_source_sha256=sha(Path(__file__).with_name('e4b_tail_queries.py')) if args.tail_queries else None,
                     tf32_adapters=args.tf32_adapters,
                     tf32_source_sha256=sha(Path(__file__).with_name('e4b_tf32_lora.py')) if args.tf32_adapters else None,
                     deterministic_algorithms=True,cublas_workspace_config=':4096:8',
                     quantization='exact published compressed-tensors INT4; no NF4 requantization'),
                 versions={n:version(n) for n in ('torch','transformers','peft','unsloth','unsloth-zoo','bitsandbytes','tensorboard')})
    stopping = False
    kernel_stack = None
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def emit(event, **fields):
        state['elapsed_seconds'] = time.monotonic()-started
        with (args.output/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event=event, seconds=state['elapsed_seconds'], **fields))+'\n')
        temporary = args.output/'manifest.json.tmp'
        temporary.write_text(json.dumps(state, indent=2)+'\n')
        temporary.replace(args.output/'manifest.json')
        tensorboard_event(writer,event,state['optimizer_steps'],fields)
        print(json.dumps(dict(event=event, step=state['optimizer_steps'], **fields)), flush=True)

    writer = SummaryWriter(str(tensorboard_dir),flush_secs=10)
    try:
        writer.add_text('run/recipe',json.dumps(state['recipe'],indent=2),0)
        train, validation, state['input_sha256'] = cohorts(args.data)
        if args.expected_input_manifest:
            expected=json.loads(args.expected_input_manifest.read_text())
            if state['input_sha256']!=expected['input_sha256']:
                raise ValueError('Replay inputs changed since the qualified manifest')
            state['expected_input_manifest_sha256']=sha(args.expected_input_manifest)
        vocabulary = json.loads((BASE/'config.json').read_text())['text_config']['vocab_size']
        work_config=json.loads((BASE/'config.json').read_text())
        if any(max(r['input_ids']) >= vocabulary for r in train+validation):
            raise ValueError('token outside E4B vocabulary')
        state['cohorts'] = {name:dict(windows=len(rows), tasks=len({r['source']['instance_id'] for r in rows}),
                                    kinds=Counter(r['kind'] for r in rows),
                                    input_tokens=sum(r['token_count'] for r in rows),
                                    target_tokens=sum(r['target_tokens'] for r in rows))
                           for name, rows in [('train',train), ('validation',validation)]}
        emit('loading')
        model, processor = FastModel.from_pretrained(str(BASE), max_seq_length=32768, load_in_4bit=True,
            dtype=torch.bfloat16, full_finetuning=False, local_files_only=True)
        packed = [m for m in model.modules() if getattr(m,'_unsloth_int4_packed_linear',False)]
        if not packed or any(type(m).__name__ == 'Linear4bit' for m in model.modules()):
            raise ValueError('exact packed base required; NF4 substitution refused')
        state['packed_modules'] = len(packed)
        model = FastModel.get_peft_model(model, r=32, lora_alpha=32, target_modules=TARGETS,
            finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            use_gradient_checkpointing='unsloth', lora_dropout=0., bias='none', random_state=args.seed,
            temporary_location=str(args.output/'offload'))
        if args.kernel_backend!='native' or args.unbind_inputs or args.tail_queries or args.tf32_adapters:
            from e4b_sft_kernels import install
            kernel_stack,state['kernels'],original_mlps=install(model,args.kernel_backend,args.unbind_inputs,args.tail_queries,args.tf32_adapters)
            if args.kernel_gate:
                from e4b_sft_kernel_gate import qualify
                state['kernel_gate']=qualify(model,original_mlps,args.output/'kernel-gate.json',state['kernels'])
                emit('kernel_gate',**state['kernel_gate'])
                if args.tail_queries:
                    from e4b_sft_kernel_gate import qualify_attention
                    state['attention_gate']=qualify_attention(model,args.output/'attention-gate.json')
                    emit('attention_gate',**state['attention_gate'])
        if any(p.requires_grad != ('.lora_' in n) for n,p in model.named_parameters()):
            raise ValueError('only adapter parameters may be trainable')
        parameters = [p for p in model.parameters() if p.requires_grad]
        state['trainable_parameters'] = sum(p.numel() for p in parameters)
        tokenizer = getattr(processor, 'tokenizer', processor)
        pad = tokenizer.pad_token_id
        if pad is None:
            raise ValueError('checkpoint has no pad token')
        optimizer = bnb.optim.AdamW8bit(parameters, lr=2e-5, weight_decay=.001)
        state['masked_loss_gate'] = verify_masked_loss(model,min(train,key=lambda r:r['token_count']),pad)
        emit('masked_loss_gate', **state['masked_loss_gate'])
        batches = epoch_batches(train,args.effective_batch,args.epochs,args.seed)
        state['order_sha256'] = hashlib.sha256(json.dumps(batches).encode()).hexdigest()
        steps_per_epoch = (len(train)+args.effective_batch-1)//args.effective_batch
        steps = len(batches)
        if args.max_steps:
            steps = min(steps,args.max_steps)
        initial_step = 0
        if args.resume:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            hashes = json.loads((args.resume/'sha256.json').read_text())
            if any(sha(args.resume/name) != expected for name,expected in hashes.items()):
                raise ValueError('resume checkpoint integrity mismatch')
            saved = torch.load(args.resume/'state.pt', map_location='cpu', weights_only=False)
            if (saved['input_sha256'] != state['input_sha256'] or saved['recipe'] != state['recipe']
                or saved['source_sha256'] != state['source_sha256']):
                raise ValueError('resume source, data or recipe mismatch')
            restored = set_peft_model_state_dict(model, load_file(str(args.resume/'adapter/adapter_model.safetensors')))
            if restored.unexpected_keys or any('.lora_' in key for key in restored.missing_keys):
                raise ValueError('resume adapter keys did not match the learner')
            optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng'])
            torch.cuda.set_rng_state(saved['cuda_rng'])
            initial_step = saved['step']
            state.update(saved['counters'])
            state['status'] = 'running'
            state['resumed_from'] = str(args.resume)
        if args.kernel_full_gate:
            from e4b_sft_kernel_gate import qualify_full
            state['kernel_full_gate']=qualify_full(model,train,pad,state.setdefault('kernels',{}),backward_batch,args.output/'kernel-full-gate.json')
            emit('kernel_full_gate',passed=state['kernel_full_gate']['passed'])
        full_validation = validation
        validation = validation_sample(validation,args.validation_windows)
        state['validation_tasks'] = sorted({r['source']['instance_id'] for r in validation})
        boundary_validation = full_validation if args.full_validation else validation
        state['validation_initial'] = evaluate(model, boundary_validation, pad)
        emit('validation_initial', **state['validation_initial'])

        def checkpoint(step):
            destination = args.output / ('step-%06d'%step)
            destination.mkdir(exist_ok=False)
            model.save_pretrained(destination/'adapter', safe_serialization=True)
            torch.save(dict(step=step, optimizer=optimizer.state_dict(), recipe=state['recipe'],
                source_sha256=state['source_sha256'],
                input_sha256=state['input_sha256'], torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                counters={k:state[k] for k in ('optimizer_steps','completed_windows','input_tokens','target_tokens')}),
                destination/'state.pt')
            (destination/'sha256.json').write_text(json.dumps({str(p.relative_to(destination)):sha(p)
                for p in destination.rglob('*') if p.is_file()}, indent=2)+'\n')
            state['checkpoint'] = str(destination)
            emit('checkpoint', path=str(destination))

        model.train()
        for step in range(initial_step, steps):
            if (stopping or time.monotonic()-started >= args.max_seconds
                or args.stop_after_steps and step >= args.stop_after_steps):
                break
            epoch, indexes = batches[step]
            rows = [train[i] for i in indexes]
            targets = sum(r['target_tokens'] for r in rows)
            optimizer.zero_grad(set_to_none=True)
            warmup = min((step+1)/5,1.)
            decay = max(0., (steps-step)/max(1,steps-5)) if step >= 5 else 1.
            lr = 2e-5 * warmup * decay
            for group in optimizer.param_groups:
                group['lr'] = lr
            torch.cuda.reset_peak_memory_stats()
            began = time.monotonic()
            from e4b_sft_kernels import sparse_saved_work,tail_saved_work
            saved_before=sparse_saved_work(state.get('kernels',{}))+tail_saved_work(state.get('kernels',{}))
            nll = backward_batch(model,rows,pad,'cuda',args.microbatch,args.padded_tokens)
            norm = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True).item()
            if norm <= 0 or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise FloatingPointError('zero adapter or nonzero frozen-base gradient')
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in parameters):
                raise FloatingPointError('nonfinite adapter')
            torch.cuda.synchronize()
            ended=time.monotonic()
            state['optimizer_steps'] = step+1
            state['completed_windows'] += len(rows)
            state['input_tokens'] += sum(r['token_count'] for r in rows)
            state['target_tokens'] += targets
            dense_work=sum(training_work(work_config,r['token_count'],r['target_tokens'],
                state['trainable_parameters'])['total'] for r in rows)
            skipped_work=sparse_saved_work(state.get('kernels',{}))+tail_saved_work(state.get('kernels',{}))-saved_before
            emit('optimizer_step', loss=nll, grad_norm=norm, lr=lr,epoch=state['completed_windows']/len(train),
                 elapsed=ended-began,host_begin=began,host_end=ended,
                 useful_matrix_flops=dense_work-skipped_work,dense_reference_matrix_flops=dense_work,
                 skipped_zero_gradient_matrix_flops=skipped_work,
                 input_tokens=sum(r['token_count'] for r in rows),
                 target_tokens=targets, peak_allocated=torch.cuda.max_memory_allocated())
            epoch_boundary = (step+1)%steps_per_epoch == 0
            if epoch_boundary:
                metrics = evaluate(model,boundary_validation,pad)
                state.setdefault('validation_epochs',[]).append(dict(epoch=epoch,metrics=metrics))
                emit('validation_epoch',epoch=epoch,**metrics)
            elif args.validation_interval and (step+1)%args.validation_interval == 0:
                emit('validation_periodic',optimizer_step=step+1,**evaluate(model,validation,pad))
            if (step+1)%args.checkpoint_steps == 0 or epoch_boundary:
                checkpoint(step+1)
        if state.get('checkpoint') != str(args.output/('step-%06d'%state['optimizer_steps'])):
            checkpoint(state['optimizer_steps'])
        state['validation_final'] = (state['validation_epochs'][-1]['metrics']
            if state.get('validation_epochs') and state['optimizer_steps']%steps_per_epoch==0
            else evaluate(model,boundary_validation,pad))
        state['status'] = ('complete' if state['optimizer_steps'] == steps else
                           'interrupted' if stopping else
                           'bounded_stop' if args.stop_after_steps and state['optimizer_steps'] >= args.stop_after_steps else
                           'wall_budget_exhausted')
        state['epochs_completed'] = state['completed_windows']//len(train)
        state['full_training_complete'] = state['completed_windows'] == len(train)*args.epochs
        emit(state['status'], validation=state['validation_final'])
    except BaseException as error:
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        emit('failed', error=state['error'])
        raise
    finally:
        if kernel_stack is not None:kernel_stack.close()
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','output','resume'):
        parser.add_argument('--'+name,type=Path,required=name!='resume')
    parser.add_argument('--effective-batch',type=int,default=4)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--tensorboard-dir',type=Path)
    parser.add_argument('--microbatch',type=int,default=1)
    parser.add_argument('--padded-tokens',type=int,default=32768)
    parser.add_argument('--max-steps',type=int,default=0)
    parser.add_argument('--stop-after-steps',type=int,default=0,
        help='Checkpoint at this absolute step without changing the full learning-rate schedule; resume qualification only')
    parser.add_argument('--max-seconds',type=int,default=28800)
    parser.add_argument('--checkpoint-steps',type=int,default=100)
    parser.add_argument('--validation-windows',type=int,default=64)
    parser.add_argument('--validation-interval',type=int,default=0)
    parser.add_argument('--full-validation',action='store_true',
                        help='Evaluate all external validation windows before and after training.')
    parser.add_argument('--kernel-backend',choices=('native','fused-mlp','native-sparse-mlp','fused-sparse-mlp'),default='native')
    parser.add_argument('--unbind-inputs',action='store_true')
    parser.add_argument('--kernel-gate',action='store_true',help='Run represented-input FP64 MLP output/gradient gates before optimizer updates')
    parser.add_argument('--kernel-full-gate',action='store_true',help='Compare native/candidate full-model gradients at identical nonzero adapters before training')
    parser.add_argument('--seed',type=int,default=3407)
    parser.add_argument('--tail-queries',action='store_true',help='Experimental supervised suffix queries in shared-KV layers; preserve full K/V and native evaluation')
    parser.add_argument('--tf32-adapters',action='store_true',help='Experimental TF32 tensor-core FP32 adapter GEMMs during training only; requires numerical/quality qualification')
    parser.add_argument('--expected-input-manifest',type=Path,help='Refuse changed replay bytes before loading the model or updating any adapter')
    args = parser.parse_args()
    if min(args.effective_batch,args.microbatch,args.epochs,args.padded_tokens,args.max_seconds,args.checkpoint_steps,args.validation_windows)<=0 or min(args.max_steps,args.stop_after_steps,args.validation_interval)<0:
        parser.error('invalid count or budget')
    run(args)


if __name__ == '__main__':
    main()
