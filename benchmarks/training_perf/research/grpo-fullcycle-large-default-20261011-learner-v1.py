"""Default-off private binding of original complete-K6 GRPO to a resident policy.

The caller supplies the admitted native policy factory, full-policy execution
scope, original module and current head arithmetic. No source module is patched,
no framework is imported and no old admission is reused by this preparation.
"""
import ast
import inspect
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'
KIND = 'grpo_fullcycle_large_native_resident_default_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def private_namespace(module):
    namespace = dict(module.__dict__)
    for name, value in module.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is module.__dict__:
            bound = FunctionType(value.__code__, namespace, value.__name__,
                                 value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__
            namespace[name] = bound
    return namespace


def bind(original, head_arithmetic, resident_factory, resident_execution,
         native_policy_guard, frozen_fingerprints, gradient_mean_allreduce, *, enabled=False):
    """Prepare the original parser, loss, AdamW/export/reload/resume machinery.

    resident_execution(policy) must enclose actual complete-policy forward AND
    backward, including grouped raw readiness, checkpoint recomputation and
    retirement. A four-layer operation scope is not a full-policy scope.
    native_policy_guard must check all410 original packed projection bindings,
    all220 trainable LoRA tensors, native mask/positions, no CPU activation or
    weight storage, source identities and full60 group coverage. The caller owns
    setup and this runtime witness; this binding does not invent one.
    frozen_fingerprints replaces only the old three-sentinel reader, whose two
    dense projection keys disappear when the raw owner is installed. It must
    cover the same original represented sentinels and immutable packed state.
    """
    require(enabled is True, 'Default-off genuine native resident GRPO binding')
    require(original.__name__ == 'resum_grpo_training_v1'
            and original.CONTRACT['rank'] == 32 and original.CONTRACT['alpha'] == 64
            and original.CONTRACT['clip_epsilon'] == .2
            and original.CONTRACT['kl_coefficient'] == 0.0
            and original.CONTRACT['zero_variance_optimizer_steps'] == 0,
            'Original rank32/alpha64/clipped-K6/zero-KL and zero-variance semantics')
    require(all(callable(x) for x in (resident_execution, native_policy_guard, frozen_fingerprints,
                                     gradient_mean_allreduce))
            and callable(resident_factory.make_policy) and callable(resident_factory.init_policy),
            'Caller-bound complete resident setup and lifetime witnesses')
    require(head_arithmetic.__name__ == 'qat_bf16_softcap_logprobs_v1',
            'Original native head-output-dtype softcap, then FP32 log_softmax')
    namespace = private_namespace(original)
    resum_namespace = private_namespace(original.old.resum)
    resum_namespace['selected_logprobs'] = head_arithmetic.selected_logprobs
    # The original segment_loss's globals now resolve the exact current head
    # function on this private facade. The imported shared module stays intact.
    old_namespace = dict(original.old.__dict__)
    old_namespace.update(resum=SimpleNamespace(**resum_namespace),
                         frozen_base_fingerprints=frozen_fingerprints)
    sync = dict(pending=False)
    def assert_frozen_base(policy):
        if sync['pending']:
            gradient_mean_allreduce(policy)
            sync['pending'] = False
        return original.old.assert_frozen_base(policy)
    old_namespace['assert_frozen_base'] = assert_frozen_base
    namespace['old'] = SimpleNamespace(**old_namespace)
    contract = dict(original._BASE_CONTRACT)
    contract.update(kind=KIND, activation_storage='gpu', policy_factory=KIND,
                    combined_token_ceiling=32768,
                    policy_value_source='actual_native_resident_policy_selected_logprobs',
                    policy_gradient='native_W4_forward_represented_BF16_input_VJP_original_LoRA_autograd',
                    score_arithmetic='head_dtype_softcap_then_float32_log_softmax',
                    native_exact_backward_claim=False,
                    full_policy_numerical_qualified=False, quality_qualified=False)
    namespace.update(_BASE_CONTRACT=contract, CONTRACT=dict(contract),
                     POLICY_FACTORIES=(KIND,), factory=resident_factory,
                     SOURCE_RECORD=HERE / (PREFIX + 'source-record-v1.json'),
                     ADMISSIONS=HERE / (PREFIX + 'admissions-v1.json'),
                     _GROUP=None, _PREPARATION=None, _ACTIVE_ADMISSION=None,
                     _AUDIT_DIRECTORY=None)

    def configure_policy_factory(name):
        require(name == KIND, 'Only explicit source-bound resident factory')
        namespace['factory'] = resident_factory
        namespace['CONTRACT'] = dict(contract)

    def backward_segment(policy, rollout, segment, advantage, device):
        require(1 < len(segment.input_ids) <= 32768, 'Original complete segment within32768')
        native_policy_guard(policy)
        with resident_execution(policy):
            loss = namespace['paper_segment_loss'](policy, rollout, segment, advantage, device)
            namespace['old'].resum._train_collective_finite_loss(loss, device)
            scalar = loss.detach().item()
            (loss * namespace['dist'].get_world_size()).backward()
        sync['pending'] = True
        return scalar

    original_audit = namespace['audit_rollout_parity']

    def audit_rollout_parity(policy, schedule, device):
        native_policy_guard(policy)
        had, old, forward = 'forward' in policy.__dict__, policy.__dict__.get('forward'), policy.forward
        def audited_forward(_policy, *args, **kwargs):
            # The original audit encloses each call in no_grad and sets eval.
            # Each exact call gets a fresh15-window forward-only owner pass.
            with resident_execution(policy):
                return forward(*args, **kwargs)
        replacement = MethodType(audited_forward, policy)
        policy.forward = replacement
        completed = False
        try:
            result = original_audit(policy, schedule, device)
            completed = True
            return result
        finally:
            if completed:
                require(policy.__dict__.get('forward') is replacement, 'Owned audit forward wrapper')
                if had: policy.forward = old
                else: del policy.forward

    namespace.update(configure_policy_factory=configure_policy_factory,
                     backward_segment=backward_segment, audit_rollout_parity=audit_rollout_parity)
    # New typed admission/review kinds bind the original resource, input,
    # source, review, cgroup and lease checks. No registry is written here.
    function = namespace['_parent_admission']
    replacements = {'resum_grpo_training_admissions_v1': KIND + '_admissions',
                    'resum_grpo_training_v1_source_review': KIND + '_source_review'}
    found = [x for x in function.__code__.co_consts if isinstance(x, str) and x in replacements]
    require(len(found) == 2, 'Exactly two original explicit admission kind seams')
    code = function.__code__.replace(co_consts=tuple(
        replacements.get(x, x) if isinstance(x, str) else x for x in function.__code__.co_consts))
    namespace['_parent_admission'] = FunctionType(code, namespace, function.__name__,
                                                  function.__defaults__, function.__closure__)
    namespace['_parent_admission'].__kwdefaults__ = function.__kwdefaults__
    namespace['main'] = lambda: (_ for _ in ()).throw(ValueError('Root-bound update only; default CLI is off'))
    return SimpleNamespace(**namespace)


def verify_original_seams(original_source, native_value_source):
    """Bounded source-only evidence about the retained objective and old blocker."""
    trees = [ast.parse(source) for source in (original_source, native_value_source)]
    funcs = [{n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)} for tree in trees]
    paper = ast.unparse(funcs[0]['paper_segment_loss'])
    require("chunk_size=128, clip_epsilon=0.2" in paper
            and "_GROUP['denominators'][key]" in paper
            and "_GROUP['interval_count']" in paper,
            'Original complete-group compaction and clipping math')
    old_paper = ast.unparse(funcs[1]['paper_segment_loss'])
    require('native_surrogate_value' in old_paper, 'Retained native-value derivative-surrogate blocker')
    require("activation_storage_context('cpu')" in ast.unparse(funcs[0]['backward_segment']),
            'Retained original CPU activation-storage blocker')
    require('activation_storage_context' not in inspect.getsource(bind),
            'Candidate binding installs no CPU saved-tensor context')
    return dict(original_clip_epsilon=.2, original_KL_coefficient=0.0,
                original_selected_logprob_chunk=128, original_compaction_normalization=True,
                native_value_surrogate_removed_from_candidate=True,
                original_CPU_saved_activation_context_removed_from_candidate=True,
                old_blockers_retained=True, full_policy_runtime_qualified=False)


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"full_cycle_bound":false}')
