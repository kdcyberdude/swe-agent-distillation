"""Actual small Gemma4/nonreentrant/SAC CPU proof; no model files or GPUs."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import e2b_embedding_leaf_sft_v2_resume_20261008 as entry


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def extracted(path, name, kind, globals_dict):
    node = next(node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, kind) and node.name == name)
    program = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(program), str(path), 'exec'), globals_dict)
    return globals_dict[name], hashlib.sha256(ast.dump(node).encode()).hexdigest()


def main():
    global torch
    began = time.monotonic(); stop = threading.Event(); os.sched_setaffinity(0, {46, 47})
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    monitor = threading.Thread(target=guard, daemon=True); monitor.start()
    output = HERE / 'e2b-embedding-leaf-resume-20261008-cpu-proof-v2.json'
    if output.exists():
        raise ValueError('Create-only CPU proof')
    checks = []
    def passed(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append({'name': name, 'pass': True})
    with tempfile.TemporaryDirectory(prefix='embedding-leaf-off-') as temporary:
        target = Path(temporary) / 'never'
        run = subprocess.run([sys.executable, str(HERE / 'e2b_embedding_leaf_sft_v2_resume_20261008.py'),
            '--leaf-arm', 'pruned', '--plan', '/does-not-exist', '--output', str(target)],
            capture_output=True, text=True, check=True, timeout=10)
        passed('defaultoff_no_plan_framework_output_or_GPU', json.loads(run.stdout)['framework_imports'] == [] and not target.exists())
        held = Path(temporary) / 'held.json'; held.write_text(json.dumps({'dispatch_admitted': False}))
        run = subprocess.run([sys.executable, str(HERE / 'e2b_embedding_leaf_sft_v2_resume_20261008.py'),
            '--run', '--leaf-arm', 'pruned', '--plan', str(held), '--output', str(target)], capture_output=True, text=True, timeout=10)
        passed('unadmitted_run_rejects_before_framework_or_output', run.returncode != 0 and not target.exists()
            and 'requires explicit root admission' in run.stderr)
    import torch
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    from transformers.modeling_utils import PreTrainedModel
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
    import selective_checkpointing
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
    LoRA, lora_AST = extracted(HERE.parent / 'sft.py', 'LoRA', ast.ClassDef, {'torch': torch})
    selected_logprobs, objective_AST = extracted(ROOT / 'benchmarks/resum_training.py', 'selected_logprobs', ast.FunctionDef, {'Any': Any})
    config = Gemma4TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        global_head_dim=8, hidden_size_per_layer_input=8, vocab_size_per_layer_input=64,
        num_kv_shared_layers=1, use_double_wide_mlp=True,
        layer_types=['sliding_attention', 'full_attention', 'full_attention'], sliding_window=4,
        max_position_embeddings=32, use_cache=False, attention_dropout=0.,
        rope_parameters={'sliding_attention': {'rope_type': 'default', 'rope_theta': 10000.},
            'full_attention': {'rope_type': 'default', 'rope_theta': 10000.}})
    config._attn_implementation = 'eager'
    torch.manual_seed(407)
    template = Gemma4TextModel(config).to(dtype=torch.bfloat16)
    template.requires_grad_(False)
    for layer in template.layers:
        for name in ('q_proj', 'v_proj'):
            projection = getattr(layer.self_attn, name, None)
            if isinstance(projection, torch.nn.Linear):
                setattr(layer.self_attn, name, LoRA(projection))
    names = [name for name, parameter in template.named_parameters() if parameter.requires_grad]
    passed('tiny_actual_Gemma4_frozen_embeddings_rank32_q_v_LoRA_and_sharedKV_PLE', len(names) == 10
        and all('lora_' in name for name in names)
        and not template.embed_tokens.weight.requires_grad and not template.embed_tokens_per_layer.weight.requires_grad)
    original_methods = (PreTrainedModel.gradient_checkpointing_enable, PreTrainedModel.enable_input_require_grads)
    contracts = []
    for cache_mode in ('none', 'mlp_half', 'mlp_window_capacity_24GiB', 'mlp_window_capacity_32GiB'):
        models = {arm: copy.deepcopy(template) for arm in ('native', 'pruned')}
        records, witnesses, cache_counts = {}, {}, {}
        for arm, model in models.items():
            witness = {}; restore = entry.install(PreTrainedModel, Gemma4TextModel, torch, names, arm, witness)
            original_capacity = torch.cuda.get_device_properties
            try:
                kwargs = {'use_reentrant': False}
                metadata = None
                if cache_mode != 'none':
                    if cache_mode.startswith('mlp_window_capacity_'):
                        # Only policy capacity metadata is supplied; no CUDA API is invoked.
                        from types import SimpleNamespace
                        GiB = 24 if '24GiB' in cache_mode else 32
                        torch.cuda.get_device_properties = lambda *unused: SimpleNamespace(total_memory=GiB * 2**30)
                        configure_mode = 'mlp_window_capacity'
                    else:
                        configure_mode = cache_mode
                    kwargs['context_fn'], metadata = selective_checkpointing.configure(model, configure_mode)
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                optimizer = torch.optim.AdamW(parameters, lr=1e-3)
                head = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
                head.weight = model.embed_tokens.weight
                observation = []
                for update, length in enumerate((5, 7, 9), 1):
                    optimizer.zero_grad(set_to_none=True)
                    ids = (torch.arange(length, dtype=torch.long) % 62 + 1)
                    states = model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)
                    positions = torch.arange(2, length)
                    logprobs = selected_logprobs(states, head, ids, positions, chunk_size=2, softcap=30.)
                    loss = -logprobs.sum() / len(positions)
                    loss.backward()
                    gradients = {name: digest(parameter.grad) for name, parameter in model.named_parameters() if parameter.requires_grad}
                    passed(cache_mode + '_' + arm + '_update' + str(update) + '_all_LoRA_grads_finite_frozen_base_none',
                        len(gradients) == len(names) and all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in parameters) and all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad))
                    if update > 1:
                        passed(cache_mode + '_' + arm + '_nonzero_A_after_update' + str(update), any(
                            bool(parameter.grad.ne(0).any()) for name, parameter in model.named_parameters() if 'lora_A' in name))
                    norm = torch.stack([parameter.grad.double().square().sum() for parameter in parameters]).sum().sqrt()
                    with torch.no_grad():
                        for parameter in parameters:
                            parameter.grad.mul_(min(1., 1. / float(norm)))
                    optimizer.step()
                    observation.append({'update': update, 'states_sha256': digest(states), 'loss_bytes_sha256': digest(loss.reshape(1)),
                        'all_parameter_gradient_sha256': gradients,
                        'adapters': {name: digest(parameter) for name, parameter in model.named_parameters() if parameter.requires_grad},
                        'Adam': {name: {key: digest(value.reshape(1) if value.ndim == 0 else value) for key, value in optimizer.state[parameter].items()}
                            for name, parameter in model.named_parameters() if parameter.requires_grad}})
                records[arm] = observation
                cache_counts[arm] = metadata
            finally:
                torch.cuda.get_device_properties = original_capacity
                restore()
            witnesses[arm] = witness
            passed(cache_mode + '_' + arm + '_methods_and_only_own_observer_hooks_restored',
                original_methods == (PreTrainedModel.gradient_checkpointing_enable, PreTrainedModel.enable_input_require_grads)
                and witness['existing_or_original_input_gradient_hooks_removed'] == 0 and witness['pending_checkpoint_contexts'] == 0)
        passed(cache_mode + '_all_outputs_losses_LoRA_gradients_adapters_Adam_bytes_exact_all3updates', records['native'] == records['pruned'])
        passed(cache_mode + '_forced_embedding_leaf_removed_only_candidate',
            witnesses['native']['calls']['original_enable_calls'] == 1
            and witnesses['pruned']['calls']['suppressed_enable_calls'] == 1
            and all(row['requires_grad'] for row in witnesses['native']['embedding_outputs'])
            and all(not row['requires_grad'] for row in witnesses['pruned']['embedding_outputs']))
        if cache_mode != 'none':
            passed(cache_mode + '_actual_SAC_saved_and_replayed', all(
                cache_counts[arm]['counts']['saved_calls'] > 0 and cache_counts[arm]['counts']['reused_calls'] > 0 for arm in models))
        contracts.append({'mode': cache_mode, 'exact_all3updates': True, 'records': records,
            'witnesses': witnesses, 'cache_metadata': cache_counts})
    fallthroughs = []
    for reason in ('reentrant', 'default_kwargs', 'trainable_embedding', 'PEFT', 'wrong_names', 'existing_hook', 'parent_registered_hook', 'outside_checkpoint'):
        model = copy.deepcopy(template); witness = {}; expected = names
        if reason == 'trainable_embedding':
            model.embed_tokens.weight.requires_grad_(True)
        if reason == 'PEFT':
            model._hf_peft_config_loaded = True
        if reason == 'wrong_names':
            expected = names[:-1]
        existing = None
        if reason == 'existing_hook':
            model.enable_input_require_grads()
            existing = dict(model.embed_tokens._forward_hooks)
        if reason == 'parent_registered_hook':
            model.embed_tokens.register_forward_hook(lambda module, inputs, output: output.requires_grad_(True))
            existing = dict(model.embed_tokens._forward_hooks)
            passed('parent_registered_hook_has_no_inner_model_handle', not hasattr(model, '_require_grads_hooks') and not hasattr(model, '_require_grads_hook'))
        restore = entry.install(PreTrainedModel, Gemma4TextModel, torch, expected, 'pruned', witness)
        try:
            if reason == 'outside_checkpoint':
                model.enable_input_require_grads()
            elif reason == 'default_kwargs':
                model.gradient_checkpointing_enable()
            else:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': reason == 'reentrant'})
            embedding = model.embed_tokens(torch.tensor([[1, 2]]))
            passed(reason + '_falls_through_original_embedding_grad_hook', embedding.requires_grad
                and len(model.embed_tokens._forward_hooks) > 0
                and (existing is None or all(model.embed_tokens._forward_hooks.get(key) is value for key, value in existing.items())))
        finally:
            restore()
        passed(reason + '_not_suppressed_no_existing_hook_removed', witness['calls'].get('suppressed_enable_calls', 0) == 0
            and witness['existing_or_original_input_gradient_hooks_removed'] == 0)
        fallthroughs.append({'reason': reason, 'witness': witness})
    passed('zero_CUDA_context_and_CPU_only_tensors', not torch.cuda.is_initialized()
        and all(parameter.device.type == 'cpu' for model in models.values() for parameter in model.parameters()))
    stop.set(); monitor.join(timeout=1)
    installed = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
    sources = [HERE / 'e2b_embedding_leaf_sft_v2_resume_20261008.py', Path(__file__), HERE.parent / 'sft.py',
        ROOT / 'benchmarks/resum_training.py', HERE.parent / 'selective_checkpointing.py',
        installed / 'transformers/modeling_utils.py', installed / 'transformers/modeling_layers.py',
        installed / 'transformers/models/gemma4/modeling_gemma4.py', installed / 'transformers/models/gemma4/configuration_gemma4.py',
        installed / 'torch/utils/checkpoint.py']
    report = {'schema': 'e2b_embedding_leaf_CPU_proof_v2', 'status': 'PASS', 'checks': checks, 'check_count': len(checks),
        'source_sha256': {str(path): entry.sha(path) for path in sources}, 'actual_Gemma4_tiny_config': config.to_dict(),
        'original_SFT_LoRA_AST_sha256': lora_AST, 'original_selected_logprobs_AST_sha256': objective_AST,
        'contracts': contracts, 'guard_fallthroughs': fallthroughs, 'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)),
            'torch_threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
            'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'RAM_cap_GiB': 2, 'CUDA_initialized': torch.cuda.is_initialized(), 'GPU_training_calls': 0},
        'scope': 'Actual installed small BF16 Gemma4, original rank32 LoRA class/objective, three continuous Adam updates and native nonreentrant/SAC; full E2B custom attention/fused norm/DDP GPU trajectory and state not yet screened.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'check_count': len(checks), 'proof_sha256': entry.sha(output), 'CPU_resources': report['CPU_resources']}))


if __name__ == '__main__':
    main()
