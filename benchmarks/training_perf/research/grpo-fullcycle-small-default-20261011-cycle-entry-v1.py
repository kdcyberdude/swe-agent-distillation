"""Default-off typed32K successor over the original current-boot K6 parent.

Actor arithmetic/identity and actual behavior q remain original v2. The tiled
learner is explicitly v3; old8K authority cannot admit this separate cohort.
Original file export/fresh reload remains a diagnostic residency limitation.
"""
import ast
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-small-default-20261011-'
ACTOR_ARITHMETIC = 'default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'
LEARNER_ARITHMETIC = 'default_BF16_body_centeredBF16_tiled_attention_FP32_head_stable_selected_VJP_v3'
ROOT_OPTIN = 'SMALL_GRPO32K_TILED_CURRENT_ROOT_ADMITTED'
PINS = {
    'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py': '1285033878f083dd15b06bbd4ae8494bfbcf433a499ae36bb1123cacb93128c3',
    'e2b_offpolicy_cycle_core_v2.py': 'b223e89094ad864bd1b144fd5cc8e0d81dccd11dd0b95303fcf844ed00a08149',
    'grpo-32k-context-resume-20261011-budget-fork-v1.py': 'e39303ce11088b4be2ce2f23bb828511bb306cea971b97cd677fc1e50608f15b',
    'e2b-grpo-astra-original-cycle-independent-review-resume-20261011-refcheck-v2.py': '4bbc11d9b176854d7501008c652b6ac4e04a444922923325781a8a2e19fddc8d',
    'e2b-grpo-astra-original-cycle-resume-20261011-refcheck-v1.py': '201c78046a58b5f874565c4c030704fd330c44f7eea3f004b6984097af99564d',
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def source(name):
    raw = (HERE / name).read_bytes()
    require(len(raw) <= 2**20 and hashlib.sha256(raw).hexdigest() == PINS[name], 'Frozen successor provider changed: ' + name)
    return raw.decode()


def load(name):
    path = HERE / name
    if name in PINS:
        source(name)
    spec = importlib.util.spec_from_file_location('_small_cycle_' + path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def transform(code, seams):
    old = code
    for before, after in seams:
        require(code.count(before) == 1, 'One exact fullcycle seam required: ' + before)
        code = code.replace(before, after, 1)
    inverse = code
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'One exact fullcycle inverse required')
        inverse = inverse.replace(after, before, 1)
    require(inverse == old, 'Whole fullcycle source inverse failed')
    ast.parse(code)
    return code


def entry_seams():
    return [("PREFIX = 'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-'",
             "PREFIX = 'grpo-fullcycle-small-default-20261011-cycle-'"),
            ("ROOT_OPTIN = 'E2B_ORIGINAL_K6_CURRENT_ROOT_ADMITTED'", 'ROOT_OPTIN = ' + repr(ROOT_OPTIN)),
            ("authority['schema'] == 'e2b_original_K6_current_boot_full_cycle_authority_v1'",
             "authority['schema'] == 'small_GRPO32K_tiled_full_cycle_authority_v1'"),
            ("prep['schema'] == 'e2b_original_K6_current_boot_full_cycle_source_preparation_v1'",
             "prep['schema'] == 'small_GRPO32K_tiled_full_cycle_source_preparation_v1'")]


def cycle_seams():
    return [("helper=value.module('benchmarks/training_perf/research/e2b_grpo_native_v5.py','_e2b_offpolicy_native_v5')",
             'helper=_TILED_NATIVE'),
            ("value.required(helper.ARITHMETIC==ARITHMETIC,'New shared-KV arithmetic identity required')",
             "value.required(helper.ARITHMETIC==LEARNER_ARITHMETIC,'Explicit tiled learner arithmetic identity required')")]


def qualification_gate(packet, authority, prep, pinned):
    binding = prep['learner_binding']
    require(packet['learner_binding'] == authority['learner_binding'] == binding,
            'New authority must explicitly publish identical changed learner binding')
    require(binding['actor_arithmetic_mode'] == packet['identity']['arithmetic_mode'] == ACTOR_ARITHMETIC
        and binding['learner_arithmetic_mode'] == LEARNER_ARITHMETIC
        and packet['learner_sequence_max'] == binding['learner_sequence_max'] == 32768
        and binding['native_selected_score_and_original_GRPO_objective_retained'] is True
        and binding['CPU_file_export_and_fresh_reload_retained'] is True
        and binding['direct_P2P_reload_qualified'] is False,
        'Typed actorv2/learnerv3/32K/objective/residency contract required')
    numerical = pinned(authority['root_tiled_numerical_review'])
    require(numerical['schema'] == 'small_GRPO32K_sparse_reference_root_review_v1'
        and numerical['passed'] is True and numerical['scopes'] == ['local', 'global']
        and numerical['same_represented_inputs_and_incoming'] is True
        and numerical['native_and_candidate_strict_gates_passed'] is True
        and numerical['FP32_reference_resolution_accepted'] is True
        and numerical['source_sha256'] == prep['numerical_source_sha256'], 'Independent bounded32K numerical review required')
    short = pinned(authority['root_retained_short_learner_review'])
    require(short['schema'] == 'small_GRPO_tiled_retained_short_learner_root_review_v1'
        and short['passed'] is True and 2 <= short['tokens'] <= 8192
        and short['same_checkpoint_adapter_segment_action_mask_incoming'] is True
        and short['native_and_candidate_selected_scores_and_all100_adapter_gradients_qualified'] is True
        and short['learner_binding_sha256'] == binding['source_sha256'], 'Retained-input short full-policy score/VJP gate required')
    fit = pinned(authority['root32K_learner_fit_review'])
    require(fit['schema'] == 'small_GRPO32K_tiled_fullpolicy_fit_root_review_v1' and fit['passed'] is True
        and fit['tokens'] == 32768 and fit['all100_adapter_gradients_finite_nonzero'] is True
        and fit['CPU_saved_activation_or_frozen_weight_offload'] is False
        and fit['learner_binding_sha256'] == binding['source_sha256'], 'Actual resident32K native full-policy FWD/VJP fit required')
    grader = pinned(authority['current_task5_reference_review'])
    require(grader['passed'] is True
        and grader['status'] == 'CURRENT_ORIGINAL_TASK5_REFERENCE_BASELINE_RESET_ACTUAL_IMAGE_RESOURCE_CLEANUP_PASS'
        and grader['reference_pytest_exit_code'] == 0 and grader['baseline_pytest_exit_code'] == 1
        and grader['excluded_tests'] == [] and grader['actual_current_grader_image'] == binding['grader_image_id'],
        'Reuse exact closed current task5 reference/baseline/image proof')


def prepared(packet):
    require(os.environ.get(ROOT_OPTIN) == '1', 'Default off; typed root fullcycle authority required')
    module = ModuleType('_small32K_typed_parent')
    module.__file__ = str(Path(__file__).resolve())
    exec(compile(transform(source('e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py'), entry_seams()),
        __file__ + ':current-parent', 'exec'), module.__dict__)
    original_protected = module.protected

    def protected(value):
        result = original_protected(value)
        result.pop('learner_binding', None)
        # Only the separately typed/qualified32K learner cap is normalized for
        # comparison to retained original actor/task/seed/reward provenance.
        require(result['learner_sequence_max'] in (8192, 32768), 'No other learner cap admitted')
        result['learner_sequence_max'] = 8192
        return result

    original_authority_gate = module.authority_gate

    def authority_gate(packet, authority, content, prep, original, **kwargs):
        qualification_gate(packet, authority, prep, module.pinned)
        return original_authority_gate(packet, authority, content, prep, original, **kwargs)

    original_preflight_source = module.preflight_source

    def preflight_source():
        return transform(original_preflight_source(), [
            ("packet['learner_sequence_max']==8192", "packet['learner_sequence_max']==32768"),
            ("len(segment['input_ids'])<=8192", "len(segment['input_ids'])<=32768"),
            ('bounded8192 learner required', 'separately qualified32K learner required'),
            ('Learner input exceeds diagnostic8192 ceiling', 'Learner input exceeds combined32768 ceiling')])

    module.protected, module.authority_gate, module.preflight_source = protected, authority_gate, preflight_source
    module.current_gate(packet, initial='--run' in sys.argv)
    binding = load(PREFIX + 'tiled-binding-v1.py')
    runtime_native = None

    class LazyNative:
        ARITHMETIC = LEARNER_ARITHMETIC
        def __getattr__(self, name):
            nonlocal runtime_native
            if runtime_native is None:
                module.current_gate(packet)
                import torch
                runtime_native = binding.create(torch, enabled=True).native
            return getattr(runtime_native, name)

    core_module = ModuleType('_small32K_actorv2_learnerv3_cycle')
    core_module.__dict__.update(__file__=str(HERE / 'e2b_offpolicy_cycle_core_v2.py'),
        _TILED_NATIVE=LazyNative(), LEARNER_ARITHMETIC=LEARNER_ARITHMETIC)
    exec(compile(transform(source('e2b_offpolicy_cycle_core_v2.py'), cycle_seams()),
        __file__ + ':typed-cycle', 'exec'), core_module.__dict__)
    original_private = core_module._basis._private

    def private():
        value = original_private()
        if not getattr(value, '_tiled_resume_bound', False):
            # Original serialization/restore functions, isolated arithmetic tag;
            # actor identity remainsv2 and no optimizer/RNG operation changes.
            tree = core_module._basis.original_tree()
            nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ('save_resume', 'restore_resume')]
            require(len(nodes) == 2, 'Both original resume functions required')
            namespace = {**vars(value), 'ARITHMETIC': LEARNER_ARITHMETIC}
            exec(compile(ast.Module(body=nodes, type_ignores=[]), __file__ + ':typed-resume', 'exec'), namespace)
            value.save_resume, value.restore_resume = namespace['save_resume'], namespace['restore_resume']
            value._tiled_resume_bound = True
        return value

    core_module._basis._private = private

    def core():
        names = ('native', 'validate_group', 'train_one_group', 'save_resume', 'restore_resume',
                 'export_actor_adapter', 'full_cycle', 'validate_observed_density')
        return SimpleNamespace(**{name: partial(getattr(core_module, name), protocol=core_module.PROTOCOL) for name in names},
            expected_actor_shapes=core_module.expected_actor_shapes,
            PROTOCOL=core_module.PROTOCOL, ARITHMETIC=ACTOR_ARITHMETIC)

    original_install = module.install

    def install(value):
        admission, learner = original_install(value)
        learner.core = core
        def write(path, record):
            if Path(path).name in ('learner-result.json', 'arithmetic-context.json'):
                record = {**record, 'schema': 'small_GRPO32K_typed_learner_v1',
                    'optimization_protocol': core_module.PROTOCOL,
                    'arithmetic_mode': LEARNER_ARITHMETIC,
                    'actor_arithmetic_mode': ACTOR_ARITHMETIC, 'learner_arithmetic_mode': LEARNER_ARITHMETIC,
                    'learner_binding': value['learner_binding'], 'direct_P2P_reload_qualified': False,
                    'training_quality_qualified': False}
            learner.prepared_write(path, record)
        learner._write = write
        return admission, learner

    module.install = install
    # Reuse current strict postpatch setup and actual started-container image/
    # ownership checks at original collector CPUs12,13, never refcheck CPUs40,41.
    strict = load('e2b-grpo-astra-original-cycle-independent-review-resume-20261011-refcheck-v2.py')
    budget = load('grpo-32k-context-resume-20261011-budget-fork-v1.py')
    import e2b_offpolicy_parent_v4 as collector
    collector.context_class = lambda: budget.context_class()[0]
    original_bind_runner = collector.bind_runner
    def bind_runner(runner):
        original_bind_runner(runner)
        strict.install_runner(runner)
    collector.bind_runner = bind_runner
    module._typed_core, module._typed_install = core, install
    original_prepared = module.prepared
    def parent(value):
        runtime = original_prepared(value)
        # The strict creation helper is source-forked only to preserve native
        # collector12,13; all ownership/started-CID/image checks remain original.
        original_ref = load('e2b-grpo-astra-original-cycle-resume-20261011-refcheck-v1.py')
        helper_function = ast.get_source_segment(Path(strict.__file__).read_text(), next(node
            for node in ast.parse(Path(strict.__file__).read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == 'helpers_for'))
        before = "changed = transform(source, [(\"'--cpuset-cpus=12,13'\", \"'--cpuset-cpus=40,41'\"),\n        (\"['CpusetCpus'] == '12,13'\", \"['CpusetCpus'] == '40,41'\")])"
        scope = dict(vars(strict))
        exec(compile(transform(helper_function, [(before, 'changed = source')]), __file__ + ':strict-collector12,13', 'exec'), scope)
        helpers = scope['helpers_for'](original_ref.docker_helpers,
            (HERE / 'e2b_full_cycle_parent_v3.py').read_text(), value['learner_binding']['grader_image_id'])
        runtime.main.__globals__['collector_docker_receipts'] = helpers.collector_docker_receipts
        return runtime
    module.prepared = parent
    return module


def main():
    if not any(flag in sys.argv[1:] for flag in ('--run', '--collector')):
        print('{"default_off":true,"GPU_calls":0,"full_cycle_admitted":false}')
        return
    require(sys.argv.count('--packet') == 1, 'One root packet required')
    path = Path(sys.argv[sys.argv.index('--packet') + 1])
    require(path.is_absolute() and path.stat().st_size <= 2**21, 'Bounded absolute root packet required')
    prepared(json.loads(path.read_text())).main()


if __name__ == '__main__':
    main()
