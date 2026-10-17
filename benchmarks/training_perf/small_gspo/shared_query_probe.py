"""Bounded full-model BF16 query-selection diagnostic; never a training run."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import traceback


def compare(torch, candidate, native):
    a, b = candidate.detach().cpu().double(), native.detach().cpu().double()
    return dict(finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        relative_l2=float((a-b).norm()) / max(float(b.norm()), 1e-30),
        maximum_absolute=float((a-b).abs().max()))


def run(plan):
    output = Path('/output')
    result = dict(closed=False, passed=False, training_quality_qualified=False,
        performance_qualified=False, cases=[],
        tolerances_declared_before_evaluation=plan['tolerances'])
    restores = []
    def publish():
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    publish()
    try:
        from unsloth import FastVisionModel
        import torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        from unsloth_zoo.rl_replacements import chunked_hidden_states_selective_log_softmax
        import attention
        import e2b_local_attention
        import optimized_attention
        import head_precision
        import shared_queries
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        torch.manual_seed(3407)
        torch.backends.cuda.matmul.allow_tf32 = False
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        assert uuid.lower().removeprefix('gpu-') == plan['uuid'].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction(30*2**30/torch.cuda.get_device_properties(0).total_memory)
        result['gpu_uuid'] = uuid
        model, _ = FastVisionModel.from_pretrained(model_name=plan['model_path'],
            local_files_only=True, max_seq_length=32768, load_in_4bit=False,
            fast_inference=False, device_map={'': 0}, use_gradient_checkpointing=True)
        model = FastVisionModel.get_peft_model(model, r=32, lora_alpha=64,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            use_gradient_checkpointing=True, random_state=3407)
        from unsloth.models.vision import offload_input_embedding
        tables = [m for n, m in model.named_modules() if n.endswith('embed_tokens_per_layer')]
        assert len(tables) == 1 and not any(p.requires_grad for p in tables[0].parameters())
        offload_input_embedding(model, embeddings=tables)
        loaded = set_peft_model_state_dict(model, load_file(plan['adapter']))
        assert not loaded.unexpected_keys
        assert not any('.lora_' in name for name in loaded.missing_keys)
        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        assert len(trainable) == 706 and sum(p.numel() for p in trainable.values()) == 59719680
        FastVisionModel.for_training(model, use_gradient_checkpointing=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        restores.append(attention.install(torch, result, plan['attention_proofs']))
        restores.append(e2b_local_attention.install(torch, result, output))
        optimized, restore = optimized_attention.install(torch, result, output)
        restores.append(restore)
        selected, restore = shared_queries.install(torch, model)
        restores.append(restore)
        head, restore = head_precision.wrap(torch, chunked_hidden_states_selective_log_softmax, result)
        restores.append(restore)
        os.environ['UNSLOTH_RETURN_HIDDEN_STATES'] = '1'
        head_weight = model.get_output_embeddings().weight
        assert head_weight.shape == (262144, 1536) and not head_weight.requires_grad
        text_config = model.config.get_text_config()
        assert text_config.final_logit_softcapping == 30.
        result['head_contract'] = dict(softcap=30., temperature=1.,
            chunks='max(4, full_input_length // 4096), native B1 autotuning rule')
        behavior = torch.load(plan['behavior'], map_location='cpu', weights_only=True)
        for row_number, path in enumerate(plan['rows']):
            row = torch.load(path, map_location='cpu', weights_only=True)
            count = int(row['completion_mask'].sum())
            match = [b for b in behavior if torch.equal(b['prompt_ids'], row['prompt_ids'][0])
                and torch.equal(b['completion_ids'], row['completion_ids'][0, :count])]
            assert len(match) == 1
            old = match[0]['sampling_logps'].to('cuda')
            row = {k: v.to('cuda') for k, v in row.items()}
            optimized_attention.validate_batch(torch, row)
            ids = torch.cat((row['prompt_ids'], row['completion_ids']), 1)
            mask = torch.cat((row['prompt_mask'], row['completion_mask']), 1)
            prompt, width = row['prompt_ids'].shape[1], row['completion_ids'].shape[1]
            incoming = row['completion_mask'].float() * row['advantages'][:, None] / count
            pair = []
            for variant in ('native', 'selected'):
                model.zero_grad(set_to_none=True)
                optimized['learner'] = True
                selected.update(enabled=variant == 'selected', start=prompt-1)
                torch.cuda.synchronize()
                began = time.monotonic()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hidden = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                    assert hidden.shape[-1] == 1536
                    hidden = hidden[:, -(width+1):-1]
                    hidden_copy = hidden.detach().cpu()
                    logps = head(hidden, head_weight, row['completion_ids'],
                        chunks=max(4, ids.shape[1]//4096), logit_softcapping=30., temperature=1.)
                    # A fixed nonzero policy-log-probability VJP exposes every
                    # adapter path even when this particular response is clipped.
                    (logps * incoming).sum().backward()
                torch.cuda.synchronize()
                elapsed = time.monotonic()-began
                sequence_log_ratio = float((logps[0, :count].detach()-old).mean())
                ratio = math.exp(sequence_log_ratio)
                advantage = float(row['advantages'][0])
                branch = ratio > 1.0004 if advantage > 0 else ratio < .9997
                gradients = {n: None if p.grad is None else p.grad.detach().cpu().clone()
                             for n, p in trainable.items()}
                evidence = dict(hidden=hidden_copy, logps=logps.detach().cpu(), gradients=gradients,
                    incoming_logp_vjp=incoming.cpu(), actual_behavior_logps=old.cpu(),
                    sequence_log_ratio=sequence_log_ratio, ratio=ratio, clipped=branch, seconds=elapsed)
                torch.save(evidence, output/f'row{row_number}-{variant}.pt')
                pair.append(evidence)
                del hidden, hidden_copy, logps, gradients, evidence
            native, candidate = pair
            gradient_rows = []
            total_square = delta_square = 0.
            for name, expected in native['gradients'].items():
                actual = candidate['gradients'][name]
                if expected is None or actual is None:
                    assert expected is actual, name
                    continue
                row_compare = compare(torch, actual, expected)
                gradient_rows.append(dict(name=name, **row_compare))
                total_square += float(expected.double().square().sum())
                delta_square += float((actual.double()-expected.double()).square().sum())
            logps_compare = compare(torch, candidate['logps'][:, :count], native['logps'][:, :count])
            hidden_compare = compare(torch, candidate['hidden'][:, :count], native['hidden'][:, :count])
            aggregate = (delta_square/max(total_square, 1e-30))**.5
            sequence_delta = abs(candidate['sequence_log_ratio']-native['sequence_log_ratio'])
            tolerance = plan['tolerances']
            passed = (total_square > 0 and all(g['finite'] for g in gradient_rows)
                and aggregate <= tolerance['aggregate_adapter_gradient_relative_l2']
                and hidden_compare['finite'] and hidden_compare['relative_l2'] <= tolerance['hidden_relative_l2']
                and logps_compare['finite'] and logps_compare['maximum_absolute'] <= tolerance['logp_maximum_absolute']
                and sequence_delta <= tolerance['sequence_log_ratio_absolute']
                and native['clipped'] == candidate['clipped'])
            result['cases'].append(dict(source=path, valid_completion_tokens=count,
                hidden=hidden_compare, logps=logps_compare, aggregate_gradient_relative_l2=aggregate,
                gradient_comparisons=gradient_rows, sequence_log_ratio_delta=sequence_delta,
                clipping_branch_equal=native['clipped'] == candidate['clipped'],
                native_seconds=native['seconds'], selected_seconds=candidate['seconds'], passed=passed))
            publish()
            del pair, native, candidate
            if not passed:
                raise ValueError('Full-model BF16 query-selection gate failed; candidate not promoted')
        result['passed'] = len(result['cases']) == len(plan['rows'])
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    finally:
        for restore in reversed(restores):
            restore()
        result['closed'] = True
        publish()
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text())))
