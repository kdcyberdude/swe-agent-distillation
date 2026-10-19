"""Short retained-prompt actor qualification before a six-rank GSPO pilot."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import traceback


def run(plan):
    output = Path('/output')
    result = dict(closed=False, passed=False, cases=[], training_quality_qualified=False,
        performance_qualified=False, scope='Sixteen-token actor diagnostic at a common retained checkpoint')
    restores = []
    def publish():
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    publish()
    try:
        from unsloth import FastVisionModel
        import torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import LogitsProcessorList
        from unsloth.models.vision import offload_input_embedding
        import attention
        import e2b_local_attention
        import decode_graph
        import grouped_decode_binding
        from behavior import Recorder
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        torch.manual_seed(3407)
        torch.backends.cuda.matmul.allow_tf32 = False
        props = torch.cuda.get_device_properties(0)
        assert str(props.uuid).lower().removeprefix('gpu-') == plan['uuid'].lower().removeprefix('gpu-')
        capacity = 30 if props.total_memory > 28*2**30 else 23
        torch.cuda.set_per_process_memory_fraction(capacity*2**30/props.total_memory)
        result.update(gpu_uuid=str(props.uuid), device=props.name)
        model, processor = FastVisionModel.from_pretrained(model_name=plan['model_path'],
            local_files_only=True, max_seq_length=32768, load_in_4bit=False,
            fast_inference=False, device_map={'': 0}, use_gradient_checkpointing=True)
        model = FastVisionModel.get_peft_model(model, r=32, lora_alpha=64,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            use_gradient_checkpointing=True, random_state=3407)
        tables = [m for n, m in model.named_modules() if n.endswith('embed_tokens_per_layer')]
        assert len(tables) == 1 and not any(p.requires_grad for p in tables[0].parameters())
        offload_input_embedding(model, embeddings=tables)
        loaded = set_peft_model_state_dict(model, load_file(plan['adapter']))
        assert not loaded.unexpected_keys and not any('.lora_' in n for n in loaded.missing_keys)
        FastVisionModel.for_inference(model)
        restores.append(attention.install(torch, result, plan['attention_proofs']))
        restores.append(e2b_local_attention.install(torch, result, output))
        tokenizer = getattr(processor, 'tokenizer', processor)
        row = torch.load(plan['rows'][0], map_location='cpu', weights_only=True)
        for batch in plan['batches']:
            ids = row['prompt_ids'].repeat(batch, 1).to('cuda')
            mask = row['prompt_mask'].repeat(batch, 1).to('cuda')
            pairs = {}
            for variant in ('native', 'graph', 'grouped', 'grouped_graph'):
                variant_output = output/f'batch{batch}-{variant}'
                variant_output.mkdir()
                remove_grouped = None
                state = {}
                if variant.startswith('grouped'):
                    _, remove_grouped = grouped_decode_binding.install(torch, state, variant_output)
                recorder = Recorder(torch, ids.shape[1])
                torch.manual_seed(3417+batch)
                torch.cuda.synchronize()
                began = time.monotonic()
                try:
                    with torch.inference_mode(), (decode_graph.binding(torch, model, state, variant_output)
                            if 'graph' in variant else nullcontext()):
                        tokens = model.generate(input_ids=ids, attention_mask=mask,
                            max_new_tokens=16, do_sample=True, temperature=1., top_p=1., top_k=0,
                            pad_token_id=tokenizer.pad_token_id, cache_implementation='static',
                            logits_processor=LogitsProcessorList([recorder]), synced_gpus=False)
                    logps = recorder.finish(tokens)
                    torch.cuda.synchronize()
                    evidence = dict(tokens=tokens.cpu(), logps=logps.cpu(),
                        cuda_rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state(), state=state)
                    torch.save(evidence, output/f'batch{batch}-{variant}.pt')
                    assert bool(torch.isfinite(logps).all())
                    if 'graph' in variant:
                        calls = state['decode_graph_calls']
                        assert len(calls) == 1 and calls[0]['captures'] == 1 and calls[0]['replays'] > 0
                        assert len(calls[0]['exact_checks']) == 2 and all(
                            r['output_and_cache_exact'] for r in calls[0]['exact_checks'])
                        control = pairs['grouped' if variant.startswith('grouped') else 'native']
                        assert all(torch.equal(evidence[k], control[k]) for k in
                            ('tokens', 'logps', 'cuda_rng', 'cpu_rng')), 'Graph changed actor result or RNG'
                    if variant.startswith('grouped'):
                        assert set(state['grouped_decode']['gates']) == set(range(4, 35, 5))
                    pairs[variant] = evidence
                    result['cases'].append(dict(batch=batch, variant=variant, passed=True,
                        seconds=time.monotonic()-began, generated_tokens=tokens.shape[1]-ids.shape[1],
                        native_tokens_equal=torch.equal(tokens.cpu(), pairs['native']['tokens']),
                        state=state))
                    publish()
                finally:
                    if remove_grouped is not None:
                        remove_grouped()
            del pairs
        result['passed'] = len(result['cases']) == 4*len(plan['batches'])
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
