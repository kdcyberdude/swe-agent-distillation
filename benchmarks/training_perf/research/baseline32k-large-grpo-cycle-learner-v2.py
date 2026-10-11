"""Default-off original GRPO learner integration for the six-rank resident policy.

No Torch import, authority, model construction or dispatch occurs here. Root
supplies the current admitted resident factory and complete-policy scope.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import MethodType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL_UPDATE = ROOT / 'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py'
RESIDENT_BINDING = HERE / 'grpo-fullcycle-large-default-20261011-learner-v1.py'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def update_source():
    """Replace only the sharded norm calculation after replicated gradient AVG."""
    source = ORIGINAL_UPDATE.read_text()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == 'update')
    original = ast.get_source_segment(source, node)
    start = original.index('        local_sq = torch.zeros((), dtype=torch.float64, device=device)')
    end = original.index('        output = {', start)
    before = original[start:end]
    require('dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)' in before
            and 'norm = local_sq.sqrt().item()' in before,
            'Exact original shard-gradient norm seam')
    after = '''        local_sq = torch.zeros((), dtype=torch.float32, device=device)
        finite = torch.tensor(int(all(g is not None for g in gradients)), device=device)
        for gradient in gradients:
            if gradient is not None:
                if hasattr(gradient, "to_local"):
                    raise RuntimeError("Resident LoRA gradients must remain replicated")
                finite *= int(torch.isfinite(gradient).all())
                if rank == 0:
                    local_sq += gradient.float().square().sum()
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        norm_tensor = local_sq.sqrt()
        dist.broadcast(norm_tensor, src=0)
        norm = norm_tensor.item()
        if not finite.item() or not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Missing/nonfinite/zero adapter gradient")
'''
    rewritten = original[:start] + after + original[end:]
    require(rewritten.replace(after, before, 1) == original,
            'Whole original update inverse outside replicated norm block')
    # This private target is invoked by the original ReSum update wrapper.
    tree = ast.parse(rewritten)
    tree.body[0].name = '_inherited_update'
    return ast.fix_missing_locations(tree), dict(
        original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        whole_source_inverse_exact=True, replicated_norm_contributors=1,
        norm_accumulation='FP32_rank0_then_GPU_broadcast',
        original_clipping_Adam_export_restore_and_zero_variance_skip_unchanged=True)


def bind(original, head_arithmetic, resident_factory, resident_execution,
         native_policy_guard, frozen_fingerprints, gradient_mean_allreduce, *, enabled=False):
    require(enabled is True, 'Default-off root-bound native resident GRPO learner')
    spec = importlib.util.spec_from_file_location('baseline_large_grpo_resident_binding', RESIDENT_BINDING)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prepared = module.bind(original, head_arithmetic, resident_factory, resident_execution,
                           native_policy_guard, frozen_fingerprints, gradient_mean_allreduce,
                           enabled=True)
    namespace = prepared.update.__globals__
    tree, proof = update_source()
    exec(compile(tree, str(ORIGINAL_UPDATE) + ':replicated_FP32_norm', 'exec'), namespace)

    # Original reload uses two T=4 no-grad forwards around the retained adapter
    # perturb/reload equality check. Each forward requires a fresh full60 pass.
    resum = namespace['old'].resum
    original_reload = resum.verify_adapter_reload

    def verify_adapter_reload(policy, adapter_dir, *, rank):
        native_policy_guard(policy)
        had, prior, forward = 'forward' in policy.__dict__, policy.__dict__.get('forward'), policy.forward

        def scoped_forward(_policy, *args, **kwargs):
            with resident_execution(policy):
                return forward(*args, **kwargs)

        replacement = MethodType(scoped_forward, policy)
        policy.forward = replacement
        succeeded = False
        try:
            result = original_reload(policy, adapter_dir, rank=rank)
            succeeded = True
            return result
        finally:
            if succeeded:
                require(policy.__dict__.get('forward') is replacement, 'Owned native reload forward scope')
                if had:
                    policy.forward = prior
                else:
                    del policy.forward

    old_namespace = dict(vars(namespace['old']))
    old_namespace['resum'] = SimpleNamespace(**dict(vars(resum), verify_adapter_reload=verify_adapter_reload))
    namespace['old'] = SimpleNamespace(**old_namespace)
    # The original update owns default NCCL shutdown. Retire the successful
    # resident raw group first without changing the shared dist module.
    require(callable(getattr(resident_factory, 'close', None)),
            'Root-bound successful resident owner cleanup required')
    original_dist = namespace['dist']

    def destroy_process_group(group=None):
        if group is None:
            resident_factory.close()
            return original_dist.destroy_process_group()
        return original_dist.destroy_process_group(group)

    namespace['dist'] = SimpleNamespace(**dict(vars(original_dist),
                                             destroy_process_group=destroy_process_group))
    namespace['SOURCE_RECORD'] = HERE / 'baseline32k-large-grpo-cycle-source-record-v2.json'
    namespace['ADMISSIONS'] = HERE / 'baseline32k-large-grpo-cycle-admissions-v2.json'
    namespace['_baseline32k_integration_scope'] = dict(
        **proof, original_head_BF16_softcap_then_FP32_logsoftmax=True,
        original_all_action_audit_limits={'mean_abs': .02, 'maximum_abs': .10},
        original_reload_perturbation_and_equality_preserved=True,
        reload_each_T4_forward_has_complete_resident_scope=True,
        actual_full_policy_numerical_qualified=False,
        pilot_training_quality_qualified=False, broader_quality_qualified=False,
        dispatch_admitted=False)
    return SimpleNamespace(**namespace)


if __name__ == '__main__':
    update_source()
    print('{"default_off":true,"source_inverse_checked":true,"GPU_calls":0,"framework_imports":0,"dispatch_admitted":false}')
