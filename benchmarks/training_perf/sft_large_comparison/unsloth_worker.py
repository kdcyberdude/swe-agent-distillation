"""Copied Unsloth loader/LoRA SFT adapted to the retained natural-32K recipe.

The original notebook and license are saved in upstream/. The explicit
adaptations are dataset/masks, packed QAT weights, r32 q/v adapters, BF16 AdamW,
global token weighting and an equal layer split over six cards.
"""
import argparse
import json
from pathlib import Path
import re
import threading
import time
import traceback

try:
    from .common import INITIAL_SHA, adapter_digest, adapter_initial, fixture, sha, useful, write
except ImportError:
    from common import INITIAL_SHA, adapter_digest, adapter_initial, fixture, sha, useful, write


def run(plan, output):
    output.mkdir(exist_ok=False)
    result = dict(passed=False, closed=False, steps=[], events=[], arm='unsloth',
                  training_quality_qualified=False)
    write(output/'result.json', result)
    started = time.monotonic()
    request = 0
    attention_binding = None
    counter_thread=None
    counter_errors=[]
    def pm(action):
        nonlocal request
        if not plan['hardware_counters']:
            return
        write(output.parent/f'pm-request-{request}.json', dict(action=action, block=0))
        release = output.parent/f'pm-release-{request}.json'
        deadline = time.monotonic()+90
        while not release.exists():
            if time.monotonic()>deadline:
                raise TimeoutError('SFT hardware counter rendezvous timed out')
            time.sleep(.05)
        if not json.loads(release.read_text())['passed']:
            raise ValueError('Hardware collector admission failed')
        request += 1
    try:
        from unsloth import FastModel
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from importlib.metadata import version
        from safetensors import safe_open
        from safetensors.torch import save_file
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        uuids = [str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]
        if [u.lower().removeprefix('gpu-') for u in uuids] != [u.lower().removeprefix('gpu-') for u in plan['gpu_uuids']]:
            raise ValueError('Actual GPUs differ from exclusive physical GPUs0–5')
        result['gpu_uuids'] = uuids
        result['versions'] = {k:version(k) for k in ('torch','transformers','unsloth','unsloth_zoo','peft')}
        for path, digest in plan['input_sha256'].items():
            if sha(path) != digest:
                raise ValueError('Pinned input changed: '+path)
        data = fixture(plan['dataset_path'])
        config = json.loads((Path(plan['model_path'])/'config.json').read_text())['text_config']
        initial = adapter_initial(torch, config)
        identity = plan['checkpoint_identity']
        info = Path(identity['path']).stat()
        if [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] != identity['stat']:
            raise ValueError('The common QAT checkpoint stat changed')
        model, _processor = FastModel.from_pretrained(model_name=plan['model_path'], dtype=torch.bfloat16,
            max_seq_length=32768, load_in_4bit=True, full_finetuning=False,
            device_map=plan['device_map'], local_files_only=True)
        packed = [m for m in model.modules() if getattr(m, '_unsloth_int4_packed_linear', False)]
        if len(packed) < 410:
            raise ValueError('Unsloth must retain the packed QAT linears without NF4 re-quantization')
        result['packed_QAT_linear_modules'] = len(packed)
        result['actual_device_map'] = {k:str(v) for k,v in model.hf_device_map.items()}
        model = FastModel.get_peft_model(model, target_modules=['q_proj','v_proj'],
            finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=False,
            r=32, lora_alpha=64, lora_dropout=0, bias='none', random_state=7,
            use_gradient_checkpointing='unsloth')
        if sum(bool(getattr(m,'_unsloth_int4_packed_linear',False)) for m in model.modules())<410:
            raise ValueError('Adapter installation must retain the packed QAT bases')
        selected = {}
        pattern = re.compile(r'(layers\.\d+\.self_attn\.(?:q_proj|v_proj))\.lora_([AB])\.default\.weight$')
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            match = pattern.search(name)
            if match is None:
                raise ValueError('Unexpected trainable target: '+name)
            key = match[1]+'.lora_'+match[2]
            if key not in initial or tuple(initial[key].shape) != tuple(parameter.shape):
                raise ValueError('Adapter topology differs from the native QAT recipe')
            parameter.data = initial[key].to(device=parameter.device, dtype=torch.bfloat16)
            selected[key] = parameter
        if selected.keys() != initial.keys():
            raise ValueError('Missing native rank32 q/v parameters')
        parameters = [selected[k] for k in initial]
        if adapter_digest(parameters) != INITIAL_SHA:
            raise ValueError('Common initial adapter did not restore exactly')
        result['original_adapter_sha256'] = INITIAL_SHA
        save_file(initial, str(output/'initial-adapter.safetensors'))
        model.config.use_cache = False
        FastModel.for_training(model, use_gradient_checkpointing='unsloth')
        # Frozen embeddings stay frozen; the framework's checkpoint input flag
        # is execution overhead and does not add useful FLOP credit.
        matmul = torch.backends.cuda.matmul
        matmul.allow_tf32 = matmul.allow_bf16_reduced_precision_reduction = matmul.allow_fp16_reduced_precision_reduction = False
        shapes = {}
        with safe_open(Path(plan['model_path'])/'model.safetensors', framework='pt') as reader:
            for key in reader.keys():
                if key.startswith('model.language_model.layers.') and key.endswith('.weight_shape'):
                    shapes[key.removesuffix('.weight_shape')] = reader.get_tensor(key).tolist()
        if len(shapes) != 410:
            raise ValueError('Expected all410 original text projections')
        for row in data['examples']:
            row['useful_flops_estimate'] = useful(config, shapes, len(row['input_ids']), row['target_tokens'])
        result['useful_flops_per_update'] = sum(r['useful_flops_estimate'] for r in data['examples'])
        result['dataset_sha256'] = plan['dataset_sha256']
        result['input_tokens_per_update'] = data['global_input_tokens']
        result['target_tokens_per_update'] = data['global_target_tokens']
        def synchronize():
            for gpu in range(6):
                torch.cuda.synchronize(gpu)
        def optimizer_new():
            return torch.optim.AdamW(parameters, lr=1e-5)
        optimizer = optimizer_new()
        from attention import EfficientSDPA
        attention_binding=EfficientSDPA(torch,output)
        attention_binding.activate()
        input_device = model.get_input_embeddings().weight.device
        for repetition in range(100):
            if repetition == 1:
                if set(attention_binding.done)!={256,512}:
                    raise ValueError('Both actual-input attention FP64 screens must pass before measured training')
                result['attention_FP64_screens']={str(k):v for k,v in attention_binding.done.items()}
                with torch.no_grad():
                    for key, parameter in selected.items():
                        parameter.copy_(initial[key].to(parameter.device))
                optimizer = optimizer_new()
                synchronize()
                pm('start')
                result['measurement_start'] = time.monotonic()
                result['measurement_end'] = result['measurement_start']+900
                if plan['hardware_counters']:
                    def stop_counters():
                        try:
                            deadline=result['measurement_end']+1
                            while time.monotonic()<deadline:
                                time.sleep(max(0.,min(.2,deadline-time.monotonic())))
                            pm('stop')
                        except BaseException as error:
                            counter_errors.append(type(error).__name__+': '+str(error))
                    counter_thread=threading.Thread(target=stop_counters,daemon=True)
                    counter_thread.start()
            optimizer.zero_grad(set_to_none=True)
            synchronize()
            begin = time.monotonic()
            total_loss = 0.
            for index, row in enumerate(data['examples']):
                ids = torch.tensor([row['input_ids']], dtype=torch.long, device=input_device)
                labels = ids.clone(); labels[:, :row['loss_start']] = -100
                synchronize(); a = time.monotonic()
                result['phase']=f'{"warmup" if repetition==0 else "measured"}_update{repetition}_example{index}_forward'
                write(output/'result.json',result)
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    value = model(input_ids=ids, labels=labels, use_cache=False)
                    loss = value.loss * (row['target_tokens']/data['global_target_tokens'])
                    if not bool(torch.isfinite(loss)):
                        raise ValueError('Nonfinite supervised loss')
                    total_loss += float(loss.detach())
                    result['phase']=f'update{repetition}_example{index}_backward'
                    result['current_loss_contribution']=float(loss.detach())
                    write(output/'result.json',result)
                    loss.backward()
                synchronize(); b = time.monotonic()
                if repetition:
                    result['events'].append(dict(start=a, end=b, example=index,
                        update=repetition, useful_flops_estimate=row['useful_flops_estimate']))
                del value, loss, ids, labels
                write(output/'result.json', result)
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters):
                raise ValueError('Missing or nonfinite actual LoRA gradients')
            norm_squared = torch.zeros((), device=input_device, dtype=torch.float32)
            for parameter in parameters:
                norm_squared.add_(parameter.grad.float().square().sum().to(input_device))
            norm = float(norm_squared.sqrt())
            if not 0 < norm < float('inf'):
                raise ValueError('Expected a genuine nonzero supervised gradient')
            with torch.no_grad():
                for parameter in parameters:
                    parameter.grad.mul_(min(1., 1./norm))
            optimizer.step(); synchronize()
            if any(int(optimizer.state[p]['step'])!=max(1,repetition) for p in parameters):
                raise ValueError('All220 actual Adam counters must advance together')
            end = time.monotonic()
            result['steps'].append(dict(update=repetition, warmup=repetition == 0,
                start=begin, end=end, seconds=end-begin, loss=total_loss, gradient_norm=norm))
            write(output/'result.json', result)
            if repetition==0 and abs(total_loss-plan['initial_loss_reference'])>plan['initial_loss_absolute_tolerance']:
                raise ValueError('Initial full-batch loss differs from the matched native objective')
            if repetition and (repetition >= plan['pilot_steps'] if plan['pilot_steps'] else end >= result['measurement_end']):
                break
        if counter_thread is None:
            pm('stop')
        else:
            counter_thread.join(timeout=100)
            if counter_thread.is_alive() or counter_errors:
                raise ValueError('900-second hardware counter finalization failed: '+str(counter_errors))
        final = {k:p.detach().cpu().contiguous() for k,p in selected.items()}
        result['postupdate_adapter_sha256'] = adapter_digest([final[k] for k in initial])
        if result['postupdate_adapter_sha256'] == INITIAL_SHA:
            raise ValueError('The actual optimizer did not change the adapter')
        save_file(final, str(output/'final-adapter.safetensors'))
        torch.save(optimizer.state_dict(), output/'optimizer.pt')
        result.update(passed=True, measured_updates=len(result['steps'])-1,
            peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(6)])
    except BaseException as error:
        result.update(error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        if attention_binding is not None:
            attention_binding.close()
        result.update(closed=True, wall_seconds=time.monotonic()-started)
        write(output/'result.json', result)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output))
