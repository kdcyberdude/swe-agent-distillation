"""Score a retained adapter checkpoint with the original common-native scorer.

Evaluation only: no backward, clipping or optimizer updates. Keep the native
initializer, six-rank raw transport, held-out assignment and scoring arithmetic.
"""
import argparse
import ast
import hashlib
import inspect
from pathlib import Path
import uuid

try:
    from . import large_sft_run as base
    from . import large_sft_gradient_diagnostic as diagnostic
    from . import large_sft_quality as quality
except ImportError:
    import large_sft_run as base
    import large_sft_gradient_diagnostic as diagnostic
    import large_sft_quality as quality


def restore(namespace):
    from safetensors import safe_open
    torch, plan = namespace['torch'], namespace['plan']
    record = plan['retained_state']
    metadata = base.read(record['metadata']['path'])
    selected = namespace['selected']
    if len(selected) != 220 or metadata['parameter_names'] != namespace['parameter_names']:
        raise ValueError('Exact retained220 adapter names and ordering required')
    expected, actual = hashlib.sha256(), hashlib.sha256()
    with safe_open(record['payload']['path'], framework='pt', device='cpu') as checkpoint, torch.no_grad():
        for index, parameter in enumerate(selected):
            key = f'parameter_{index}'
            value, entry = checkpoint.get_tensor(key), metadata['tensors'][key]
            if (entry['distributed'] or list(value.shape) != entry['global_shape']
                or list(value.shape) != entry['local_shape'] or value.shape != parameter.shape
                or value.dtype != torch.bfloat16 or value.dtype != parameter.dtype
                or not bool(torch.isfinite(value).all()) or parameter.grad is not None):
                raise ValueError('Finite unsharded BF16 adapter shapes and empty gradients required')
            parameter.copy_(value)
            expected.update(value.contiguous().view(torch.uint8).numpy().tobytes())
            actual.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    if expected.hexdigest() != actual.hexdigest() or actual.hexdigest() != record['adapter_sha256']:
        raise ValueError('Restored adapter bytes differ from retained checkpoint')
    if namespace['optimizer'].state:
        raise ValueError('Evaluation must not restore or create Adam moments')
    return actual.hexdigest()


def verify_scalars(namespace):
    from safetensors import safe_open
    torch, policy, plan = (namespace[key] for key in ('torch','policy','plan'))
    digest = hashlib.sha256()
    with safe_open(plan['checkpoint_identity']['path'], framework='pt', device='cpu') as reader:
        if len(policy.text_model.layers) != 60:
            raise ValueError('Original60 decoder layers required')
        for index, layer in enumerate(policy.text_model.layers):
            value = layer.layer_scalar.detach()
            if hasattr(value, 'full_tensor'):
                value = value.full_tensor()
            value = value.cpu().contiguous()
            expected = reader.get_tensor(f'model.language_model.layers.{index}.layer_scalar').to(torch.bfloat16)
            if value.dtype != torch.bfloat16 or value.shape != expected.shape or not torch.equal(value.view(torch.uint8),expected.view(torch.uint8)):
                raise ValueError('Actual native checkpoint scalar differs at layer '+str(index))
            digest.update(value.view(torch.uint8).numpy().tobytes())
    if digest.hexdigest() != plan['expected_checkpoint_layer_scalar_sha256']:
        raise ValueError('All60 checkpoint scalar identity differs')
    return digest.hexdigest()


def render_quality(source):
    # A fresh evaluator has no completed training cursor to restore. Keep the
    # last successful15-window forward cursor for the original drain instead.
    source = diagnostic.replace_once(source, '            runtime.weights = original_weights',
        "            assert runtime.weights.cursor.index == 15, 'Completed all60 forward-only evaluation cursor'")
    source = diagnostic.replace_once(source,
        'Evaluation after measured training and state export; all evaluation time and board energy excluded from training MFU',
        'Evaluation-only retained adapters; zero training updates; no training MFU measurement')
    ast.parse(source)
    return source


def render_run(source):
    replace = diagnostic.replace_once
    source = replace(source, '    witness = rank_leases(output, plan)',
        '    witness = _check_rank_lease(output, plan)')
    source = replace(source,
        '        initial_parameters = [p.detach().clone() for p in selected]\n        optimizer = torch.optim.AdamW(selected, lr=1e-5)',
        '        optimizer = torch.optim.AdamW(selected, lr=1e-5)\n        scalar_digest = _verify_scalars(locals())\n        restored_digest = _restore(locals())')
    first = source.index('        rows = []\n')
    last = source.index("        require(policy._group32k_operation is owned_root_method, 'Owned native root forward method')")
    source = source[:first]+'''        torch.manual_seed(plan['evaluation_seed'])
        require(initial_digest == restored_digest, 'Exact restored adapters before held-out scoring')
        _evaluate_quality(locals())
        final_digest = adapter_digest()
        digests = [None]*6
        dist.all_gather_object(digests, final_digest)
        require(final_digest == initial_digest and len(set(digests)) == 1
            and not optimizer.state and all(p.grad is None for p in selected),
            'Unchanged identical all-six adapters; no gradients or Adam state')
        result = dict(schema='large_sft_retained_common_native_quality_v1', rank=rank,
            evaluation_complete=True, optimizer_steps=0, measured_updates=0,
            restored_adapter_sha256=restored_digest, final_adapter_sha256=final_digest,
            checkpoint_layer_scalar_sha256=scalar_digest,
            source_completed_updates=plan['retained_state']['completed_measured_updates'],
            raw_gathers=len(runtime.transport.collectives),
            source_Adam_restored=False, numerical_qualified=False, training_quality_qualified=False,
            scope='Original native held-out scoring of retained adapters; no optimizer update or MFU claim')
'''+source[last:]
    source = replace(source, 'runtime.weights.cursor.index == 30', 'runtime.weights.cursor.index == 15')
    source = replace(source, '            all220_LoRA_gradients=True, hidden_input_gradient=False, complete_group_autograd=True,',
        '            all220_LoRA_gradients=False, hidden_input_gradient=False, complete_group_autograd=False,')
    source = replace(source,
        "            source_scope='Actual native original materialization/FSDP with real natural-long inputIDs/masked loss/Adam1')",
        "            source_scope='Original native materialization/FSDP; retained adapters; held-out forward-only scoring')")
    ast.parse(source)
    return source


def validate_plan(plan):
    if (plan['mode'] != 'evaluation_only' or plan['attention'] != 'common_native'
        or plan['updates'] != 0 or plan['minimum_seconds'] != 0 or plan['evaluation_seed'] != 7
        or not 0 < plan['cost']['worker_seconds'] < plan['cost']['controller_seconds'] <= 630
        or plan['cost']['worker_seconds'] > 600 or plan['cost']['host_max_ram_gib'] > 192
        or set(plan['cost']['allocator_bytes'].values()) != {22*2**30}
        or plan['operation']['actual_tokens'] != [32140,32101,32212,32142,32078,32157]
        or plan['operation']['global_target_tokens'] != 2027
        or not plan['root_admission']['admitted']):
        raise ValueError('Bounded native evaluation-only plan with zero updates required')
    attempt = plan['root_admission']['attempt_id']
    if not isinstance(attempt, str) or uuid.UUID(hex=attempt).hex != attempt:
        raise ValueError('Canonical UUID attempt required')
    for key in ('metadata','payload'):
        record = plan['retained_state'][key]
        if (plan['source_sha256'].get(record['path']) != record['sha256']
            or base.sha(record['path']) != record['sha256']):
            raise ValueError('Retained checkpoint must be current and source-pinned')
    fixture = plan['quality_fixture']
    if plan['source_sha256'].get(fixture['path']) != fixture['sha256']:
        raise ValueError('Evaluation-only held-out fixture must be source-pinned')
    quality.load_fixture(plan)
    return plan


def rank_main(plan, output):
    native = base.load(base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py', 'retained_quality_native')
    evaluate = diagnostic.private_function(render_quality(inspect.getsource(quality.evaluate)),
        vars(quality), 'evaluate', str(__file__)+':quality')
    function = diagnostic.private_function(render_run(inspect.getsource(native.run)),
        {**vars(native), '_check_rank_lease':base.check_rank_lease,
         '_restore':restore, '_verify_scalars':verify_scalars,
         '_evaluate_quality':evaluate}, 'run', str(__file__)+':run')
    function(plan, output)


def render_controller(source):
    source = diagnostic.replace_once(source,
        '        assert trainer.returncode == 0 and released, "Training failed; inspect retained rank errors"',
        '        assert trainer.returncode == 0 and not released, "Evaluation failed; inspect retained rank errors"')
    source = diagnostic.replace_once(source,
        '        assert all(r["cleanup_complete"] and r["optimizer_steps"] >= plan["updates"] for r in results)',
        '        assert all(r["cleanup_complete"] and r["evaluation_complete"] and r["optimizer_steps"] == 0 for r in results)')
    source = diagnostic.replace_once(source,
        'summary.update(passed=True, updates=results[0]["optimizer_steps"], numerical_qualified=False,',
        'summary.update(passed=True, evaluation_complete=True, updates=0, numerical_qualified=False,')
    ast.parse(source)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    if args.rank:
        rank_main(validate_plan(base.read(args.plan)), args.output)
    else:
        function = diagnostic.private_function(render_controller(inspect.getsource(base.controller)),
            {**vars(base), 'validate_plan':validate_plan, 'ENTRY':Path(__file__).resolve()},
            'controller', str(__file__)+':controller')
        function(args.plan.absolute(), args.output.resolve())


if __name__ == '__main__':
    main()
