"""Default-off, source-pinned removal of unnecessary frozen embedding leaf VJPs.

Only the explicit nonreentrant E2B checkpoint setup can suppress creation of its
input-gradient hook. Existing hooks are never removed. Other callers fall through.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2b_compact_sft_resume_20261008 import load, sha


def install(PreTrainedModel, Gemma4TextModel, torch, expected_names, arm, witness):
    original_checkpoint = PreTrainedModel.gradient_checkpointing_enable
    original_enable = PreTrainedModel.enable_input_require_grads
    pending, observers = {}, []
    counts, layouts = Counter(), Counter()

    def scope(model, checkpoint_kwargs):
        if type(model) is not Gemma4TextModel:
            return 'other_model'
        if type(checkpoint_kwargs) is not dict or checkpoint_kwargs.get('use_reentrant') is not False:
            return 'no_explicit_nonreentrant_contract'
        if model.main_input_name != 'input_ids' or getattr(model, '_hf_peft_config_loaded', False):
            return 'different_input_or_PEFT_contract'
        embedding = model.get_input_embeddings()
        if embedding is not model.embed_tokens or any(parameter.requires_grad for parameter in embedding.parameters()):
            return 'trainable_or_different_embedding'
        if getattr(model, '_require_grads_hooks', ()) or getattr(model, '_require_grads_hook', None) is not None:
            return 'preexisting_input_gradient_hook'
        if model.get_input_embeddings()._forward_hooks:
            return 'preexisting_embedding_forward_hook'
        actual = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if actual != expected_names or any('lora_' not in name for name in actual):
            return 'different_trainable_parameters'
        return 'eligible'

    def observe(model):
        def record(module, inputs, output):
            # Scalar metadata only; do not save an input/output Tensor or gradient.
            key = (torch.is_grad_enabled(), output.requires_grad, output.is_leaf,
                   tuple(output.shape), tuple(output.stride()), str(output.dtype))
            layouts[key] += 1
        observers.append(model.get_input_embeddings().register_forward_hook(record))

    def enable(model):
        context = pending.get(id(model))
        reason = scope(model, context) if context is not None else 'outside_checkpoint_setup'
        if type(model) is Gemma4TextModel:
            counts['enable_calls'] += 1
            counts['scope_' + reason] += 1
        if arm == 'pruned' and reason == 'eligible':
            counts['suppressed_enable_calls'] += 1
            observe(model)
            return None
        result = original_enable(model)
        if type(model) is Gemma4TextModel:
            counts['original_enable_calls'] += 1
            if reason == 'eligible':
                observe(model)
        return result

    def checkpoint_enable(model, *args, **kwargs):
        contract = kwargs.get('gradient_checkpointing_kwargs', args[0] if args else None)
        reason = scope(model, contract)
        pending[id(model)] = contract
        try:
            result = original_checkpoint(model, *args, **kwargs)
            if reason == 'eligible':
                configured = [module for module in model.modules() if getattr(module, 'gradient_checkpointing', False)]
                if not configured or any(module._gradient_checkpointing_func.keywords.get('use_reentrant') is not False
                    or module._gradient_checkpointing_func.keywords.get('context_fn') is not contract.get('context_fn')
                    for module in configured):
                    raise ValueError('Original nonreentrant/SAC checkpoint contract was not preserved')
                counts['verified_nonreentrant_checkpoint_calls'] += 1
                counts['verified_checkpointed_modules'] += len(configured)
            return result
        finally:
            pending.pop(id(model), None)

    PreTrainedModel.gradient_checkpointing_enable = checkpoint_enable
    PreTrainedModel.enable_input_require_grads = enable

    def restore():
        PreTrainedModel.gradient_checkpointing_enable = original_checkpoint
        PreTrainedModel.enable_input_require_grads = original_enable
        for handle in observers:
            handle.remove()  # Only observers created by this wrapper.
        witness.update(calls=dict(counts), embedding_outputs=[{'grad_enabled': key[0], 'requires_grad': key[1],
            'is_leaf': key[2], 'shape': list(key[3]), 'stride': list(key[4]), 'dtype': key[5], 'calls': value}
            for key, value in sorted(layouts.items())], original_methods_restored=True,
            existing_or_original_input_gradient_hooks_removed=0, observer_hooks_removed=len(observers),
            tensor_clones=0, tensor_references_retained_by_observer=0, pending_checkpoint_contexts=len(pending))
    return restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--leaf-arm', choices=('native', 'pruned'), required=True)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'framework_imports': [], 'automatic_promotion': False}))
        return
    plan = json.loads(args.plan.read_text())
    if not plan['dispatch_admitted'] or plan['norm_arm'] != 'fused' or plan['leaf_arm'] != args.leaf_arm:
        raise ValueError('Embedding leaf pilot requires explicit root admission and selected fused norm')
    for path, digest in plan['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Pinned embedding leaf source changed: ' + path)
    if len(plan['expected_text_trainable_names']) != 100:
        raise ValueError('Actual E2B factory must retain all100 original LoRA trainables')
    import torch
    from transformers.modeling_utils import PreTrainedModel
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
    norm = load(plan['norm_entry'], '_e2b_embedding_leaf_selected_norm')
    rank, witness = int(os.environ['LOCAL_RANK']), {}
    restore = install(PreTrainedModel, Gemma4TextModel, torch, plan['expected_text_trainable_names'], args.leaf_arm, witness)
    completed = False
    try:
        sys.argv = [plan['norm_entry'], '--run', '--plan', str(args.plan), '--norm-arm', 'fused', '--output', str(args.output)]
        norm.main()
        completed = True
    finally:
        restore()
        calls = witness['calls']
        if completed and (calls.get('enable_calls') != 1 or calls.get('verified_nonreentrant_checkpoint_calls') != 1
            or calls.get('scope_eligible') != 1 or not witness['embedding_outputs']
            or calls.get('suppressed_enable_calls', 0) != int(args.leaf_arm == 'pruned')
            or calls.get('original_enable_calls', 0) != int(args.leaf_arm == 'native')
            or any(record['requires_grad'] is not (args.leaf_arm == 'native') for record in witness['embedding_outputs'])):
            completed = False
        witness.update(schema='e2b_embedding_leaf_SFT_runtime_v1', rank=rank, leaf_arm=args.leaf_arm,
            completed=completed, plan_sha256=sha(args.plan), entry_sha256=sha(__file__),
            original_SFT_source_forks=0, original_selected_norm_delegations=1, automatic_promotion=False)
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / f'embedding-leaf-runtime-rank{rank}.json').open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False); stream.write('\n')
        if not completed:
            raise RuntimeError('Embedding leaf pilot did not complete its exact guarded factory contract')


if __name__ == '__main__':
    main()
