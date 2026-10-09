"""Synthetic source-only original K6 preparation/native-reuse/learner/restore proof."""
import argparse
import ast
import contextlib
import copy
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
from types import FunctionType, ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import grpo31_base_epoch_remaining_binder_handoff_resume_20261008 as handoff
import grpo31_base_epoch_remaining_binder_learner_resume_20261008 as learning
import grpo31_base_epoch_remaining_binder_restore_resume_20261008 as restore
import grpo31_base_epoch_group_resume_20261008 as original
import grpo31_archived_case_export_CPU_proof_resume_20261008 as fixture
fixture.EXPORT = __import__('grpo31_archived_case_export_resume_20261008')
fixture.GROUP = original


def extracted(path, names, namespace):
    nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    nodes.extend(node for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), namespace)


def main():
    began = time.monotonic(); checks = []
    os.sched_setaffinity(0, {46}); resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Handoff source proof110s'))); signal.alarm(110)
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)
    def reject(name, function):
        try: function()
        except (ValueError, KeyError, TypeError): check(name, True)
        else: raise AssertionError('Expected rejection: ' + name)

    functions = handoff.original_functions()
    for path, names in ((handoff.RECORDS, ('records_from_binding',)),
        (handoff.MATH, ('rollout_advantages', 'compaction_denominators')), (handoff.BINDER, ('epoch_identity',))):
        reference = {'BASE': original.BASE, 'math': math, 'require': original.require}; extracted(path, names, reference)
        for name in names:
            check('Exact original semantic source ' + name, functions[name].__code__.co_code == reference[name].__code__.co_code
                and functions[name].__code__.co_consts == reference[name].__code__.co_consts)

    links = [dict(path=str(HERE / f'synthetic-handoff-export{index}.json'), sha256='a'*64,
        source_admission=dict(path=str(HERE / f'synthetic-handoff-root{index}.json'), sha256='b'*64)) for index in range(6)]
    exports = [fixture.fixture(index, reward)[3] for index, reward in enumerate((1, 1, 0, 1, 0, 1))]
    for export in exports:
        export['instance_id'] = 'fastapi_14301'
        for call in export['calls']:
            for kind in ('http', 'capacity'):
                call[kind] = dict(path=str(HERE / ('synthetic-' + kind + str(export['attempt_index']) + '.json')), sha256='c'*64)
    spec = dict(maximum_completed_attempts=6, policy=exports[0]['policy'], instance_id='fastapi_14301', base_checkpoint_sha256='1'*64,
        original_records_source=dict(path=str(handoff.RECORDS), sha256=handoff.sha(handoff.RECORDS)), earned_export_prefix=links[:2])
    group = original.assemble(exports, spec); group['export_bindings'] = links
    records, result = handoff.payloads(spec, group)
    check('Actual-shaped six-epoch complete handoff accepted synthetically', result['status'] == 'GENUINE_MIXED_REWARD_K6_CPU_HANDOFF_ONLY'
        and result['rewards'] == [1, 1, 0, 1, 0, 1] and result['calls'] == 6 and result['actions'] == 12
        and result['nonempty_compaction_intervals'] == 6 and result['optimizer_steps'] == 0)
    check('Exact original prepared records and behavior q unchanged', records == group['records'])
    group_link = dict(path=str(HERE / 'synthetic-complete-K6.json'), sha256='d'*64)
    root_link = dict(path=str(HERE / 'synthetic-complete-K6-root.json'), sha256='e'*64)
    preparation = dict(complete_group_binding=group_link, group_source_admission=root_link,
        source_model_sha256='1'*64, output_sha256='f'*64, all_six_original_attempts_still_denominator=True,
        bound_source_graph_verified_once=True)
    proof = handoff.native_proof(group, group_link, root_link, 'f'*64)
    values, gate = handoff.verify_native_reuse(proof, preparation, group, 'f'*64)
    check('Every earned CURRENT call/epoch/action reused exactly once', len(values) == 6 and gate['actions'] == 12
        and all(values[(case['rollout_id'], case['episode_segment_index'])] == current['current_native_logprobs']
                for case, current in zip(group['all_agent_cases'], group['per_case_CURRENT'])))
    check('No SUMMARY/whole-policy/native-backward claim', all(proof[key] is False for key in
        ('summary_density_qualified', 'independent_full_policy_forward_qualified', 'native_exact_backward_qualified')))
    for name, mutate in (
        ('partial K6', lambda g: g.update(completed_attempts=5)),
        ('fake common epoch', lambda g: g.update(no_fake_common_epoch=False)),
        ('optimizer claimed', lambda g: g.update(optimizer_admission=True)),
        ('quality claimed', lambda g: g.update(quality_admission=True)),
        ('changed prescribed seed', lambda g: g['episodes'][2].update(seed=0)),
        ('reward relabeled', lambda g: g['episodes'][0].update(reward=0)),
        ('record behavior q replaced', lambda g: g['records'][0]['segments'][0]['old_logprobs'].__setitem__(2, -9.)),
        ('CURRENT substituted', lambda g: g['per_case_CURRENT'][0].update(current_native_logprobs=[-9., -2.])),
        ('CURRENT nonfinite', lambda g: g['per_case_CURRENT'][0]['original_verification'].update(current_native_logprobs=[float('nan'), -2.])),
        ('strict threshold relaxed', lambda g: g['per_case_CURRENT'][0]['original_verification']['strict_current_native_vs_behavior'].update(thresholds_unchanged={'mean_abs': 1., 'max_abs': 1.})),
        ('HTTP source null', lambda g: g['per_case_CURRENT'][0].update(HTTP=None)),
        ('call epoch switched', lambda g: g['all_agent_cases'][0].update(BASE_epoch_sha256=g['per_attempt_epochs'][1]['binding_sha256'])),
        ('CURRENT call missing', lambda g: g['per_case_CURRENT'].pop()),
        ('duplicate HTTP request', lambda g: g['episodes'][1].update(request_ids=g['episodes'][0]['request_ids'])),
    ):
        bad = copy.deepcopy(group); mutate(bad); reject(name, lambda: handoff.payloads(spec, bad))
    for name, mutate in (
        ('native proof reordered', lambda p: p['cases'].reverse()),
        ('native proof wrong epoch', lambda p: p['cases'][0].update(BASE_epoch_sha256='0'*64)),
        ('native proof behavior replaced', lambda p: p.update(original_behavior_scores_replaced=True)),
        ('native proof unauthorized group', lambda p: p.update(group_source_admission=None)),
        ('native proof SUMMARY qualified', lambda p: p.update(summary_density_qualified=True)),
    ):
        bad = copy.deepcopy(proof); mutate(bad); reject(name, lambda: handoff.verify_native_reuse(bad, preparation, group, 'f'*64))
    zero_exports = [fixture.fixture(index, 1)[3] for index in range(6)]
    for old, new in zip(exports, zero_exports):
        new['instance_id'] = 'fastapi_14301'
        for old_call, new_call in zip(old['calls'], new['calls']):
            for kind in ('http', 'capacity'): new_call[kind] = old_call[kind]
    zero = original.assemble(zero_exports, spec); zero['export_bindings'] = links
    _, zero_result = handoff.payloads(spec, zero)
    check('Real equal-reward semantics preserve zero variance and no update', zero_result['status'] == 'GENUINE_ZERO_VARIANCE_K6_NO_UPDATE'
        and zero_result['advantages'] == [0.]*6 and zero_result['optimizer_steps'] == 0)

    old_paths, old_argv = (handoff.PREP, handoff.ADMITTED, handoff.OUTPUT), sys.argv
    try:
        with tempfile.TemporaryDirectory(prefix='grpo31-K6-source-proof-') as temp:
            temp = Path(temp); handoff.PREP, handoff.ADMITTED, handoff.OUTPUT = temp/'held.json', temp/'admitted.json', temp/'output'
            group_path, group_root, root = temp/'synthetic-group.json', temp/'synthetic-group-root.json', temp/'synthetic-root.json'
            for path, value in ((group_path, group), (group_root, {'synthetic_source_test': True}), (root, {'synthetic_source_test': True})):
                handoff.write(path, value)
            contract = ROOT/'grpo_workstation_lab/configs/evaluation_contract_v2.json'
            held = dict(spec, dispatch_admitted=False, default_off=True, complete_group_binding=None,
                evaluation_contract=dict(path=str(contract), sha256=handoff.sha(contract)),
                source_sha256={**handoff.SOURCE_PINS, str(contract): handoff.sha(contract), str(Path(handoff.__file__)): handoff.sha(handoff.__file__)})
            handoff.write(handoff.PREP, held)
            actual = dict(held, dispatch_admitted=True, default_off=False,
                complete_group_binding=dict(path=str(group_path), sha256=handoff.sha(group_path),
                    source_admission=dict(path=str(group_root), sha256=handoff.sha(group_root))),
                root_source_admission=dict(path=str(root), sha256=handoff.sha(root)))
            actual['source_sha256'] = {**held['source_sha256'], str(handoff.PREP): handoff.sha(handoff.PREP), str(root): handoff.sha(root)}
            handoff.write(handoff.ADMITTED, actual)
            sys.argv = [handoff.__file__, '--run', '--plan', str(handoff.ADMITTED), '--output', str(handoff.OUTPUT)]
            with contextlib.redirect_stdout(io.StringIO()): handoff.main()
            prepared_records = handoff.read(handoff.OUTPUT/'prepared_rollouts.json')
            provenance = handoff.read(handoff.OUTPUT/'prepared_provenance.json')
            native = handoff.read(handoff.OUTPUT/'native_BASE_epoch_CURRENT_reuse.json')
            check('Actual main argparse/source admission/output body accepted full-shaped synthetic group', prepared_records == records
                and handoff.read(handoff.OUTPUT/'handoff_result.json')['optimizer_steps'] == 0)
            ns = {'plain_json': json, 'Path': Path, 'old': SimpleNamespace(file_sha256=handoff.sha),
                'EVALUATION_CONTRACT': contract, 'BASE': original.BASE}
            extracted(handoff.RECORDS, ('checked_link', 'verify_preparation', 'records_from_binding'), ns)
            check('Exact original learner verify_preparation accepts produced provenance', ns['verify_preparation'](
                handoff.OUTPUT/'prepared_rollouts.json', handoff.OUTPUT/'prepared_provenance.json', '1'*64) == provenance)
            namespace = dict(_PREPARATION=provenance, _GROUP={'path': str(handoff.OUTPUT/'prepared_rollouts.json'), 'actions': 12},
                old=SimpleNamespace(file_sha256=handoff.sha), Path=Path, handoff=handoff)
            bound = FunctionType(learning.verify_native_values.__code__, namespace)
            check('Actual new native parser body uses concrete original root group and CURRENT vectors', bound(
                handoff.OUTPUT/'native_BASE_epoch_CURRENT_reuse.json') == native and len(namespace['_NATIVE_VALUES']) == 6)
            reject('Append-only actual CPU handoff rejects second output', handoff.main)
    finally: handoff.PREP, handoff.ADMITTED, handoff.OUTPUT = old_paths; sys.argv = old_argv

    # Bind the actual staged facade against a passive source module whose core
    # function code is extracted from the original files. No framework is loaded.
    passive = ModuleType('resum_grpo_training_native_value_v5')
    passive.__dict__.update(argparse=argparse, Path=Path, math=math, re=re, BASE=original.BASE,
        POLICY_FACTORIES=('qat_bf16_recomputed_policy_v25', 'qat_bf16_recomputed_policy_v26'),
        _BASE_CONTRACT={'kind': 'resum_grpo_training_native_value_v5'}, CONTRACT={'kind': 'resum_grpo_training_native_value_v5'})
    native_source = ROOT/'grpo_workstation_lab/adapters/resum_grpo_training_native_value_v1.py'
    core_source = ROOT/'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py'
    core_names = ('save_adapter', 'save_rank_state', 'restore_resume', 'adapter_checksum')
    native_names = ('native_surrogate_value', 'paper_segment_loss', 'backward_segment', 'guarded_optimizer_step')
    extracted(core_source, core_names, passive.__dict__); extracted(native_source, native_names + ('main',), passive.__dict__)
    parent = next(node for node in ast.parse(core_source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'require_execution_admission')
    parent.name = '_parent_admission'
    for node in ast.walk(parent):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = {'recomputed_serial_learner_admissions_v1': 'resum_grpo_training_native_value_admissions_v5',
                'qat_recomputed_serial_update_v1_review': 'resum_grpo_training_native_value_v5_source_review'}.get(node.value, node.value)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[parent], type_ignores=[])), 'passive_original_parent', 'exec'), passive.__dict__)
    old_module = sys.modules.get(passive.__name__); sys.modules[passive.__name__] = passive
    try:
        namespace = learning.prepared()
        for name in core_names + native_names:
            check('Learner facade exact original core code/defaults/closure ' + name,
                namespace[name].__code__ is passive.__dict__[name].__code__
                and namespace[name].__defaults__ == passive.__dict__[name].__defaults__
                and namespace[name].__kwdefaults__ == passive.__dict__[name].__kwdefaults__
                and namespace[name].__closure__ == passive.__dict__[name].__closure__)
        view = learning.RuntimeView(namespace); namespace['CONTRACT'] = {'probe': True}
        check('Restore view observes actual mutable original learner globals', view.CONTRACT == {'probe': True})
        calls = []; namespace['update'] = lambda args: calls.append(vars(args))
        sys.argv = [learning.__file__, '--run', '--rollouts', '/tmp/rollouts', '--provenance', '/tmp/provenance',
            '--output', '/tmp/output', '--native-current-values', '/tmp/native', '--policy-version', 'base',
            '--next-policy-version', 'updated', '--base-sha256', '1'*64]
        old_prepared = learning.prepared; learning.prepared = lambda: namespace
        try: learning.main()
        finally: learning.prepared = old_prepared; sys.argv = old_argv
        check('Actual staged CLI enters original main and update dispatch with passive source', len(calls) == 1
            and calls[0]['policy_version'] == 'base' and calls[0]['next_policy_version'] == 'updated')
        changed = namespace['_parent_admission'].__code__.co_consts
        check('Original parent admission registry/review names explicitly separated',
            'grpo31_BASE_epoch_native_value_admissions_v1' in changed and 'grpo31_BASE_epoch_native_value_source_review_v1' in changed)
    finally:
        if old_module is None: del sys.modules[passive.__name__]
        else: sys.modules[passive.__name__] = old_module

    # Reproduce only the source-staged original restore AST construction.
    run = next(node for node in ast.parse((ROOT/'grpo_workstation_lab/adapters/k6_restore_only_v1.py').read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'run')
    run.name = '_bound_run'
    transformer = next(node for node in ast.parse(restore.SOURCE.read_text()).body if isinstance(node, ast.ClassDef) and node.name == 'FinalRestore')
    ns = {'ast': ast, '_restore_changes': dict.fromkeys(('learner', 'frozen_before', 'frozen_after', 'scope'), 0)}
    exec(compile(ast.Module(body=[transformer], type_ignores=[]), str(restore.SOURCE), 'exec'), ns)
    original_tree = ns['FinalRestore']().visit(ast.Module(body=[run], type_ignores=[]))
    preflight, repaired, seams = restore.trees(original_tree)
    reverse = {'grpo31_BASE_epoch_native_restore_parent_v1': 'resum_native_K6_restore_parent_v1',
        'grpo31_BASE_epoch_native_value_admissions_v1': 'resum_grpo_training_native_value_admissions_v4',
        'grpo31_BASE_epoch_native_value_source_review_v1': 'resum_grpo_training_native_value_v4_source_review',
        learning.KIND: 'resum_grpo_training_native_value_v4'}
    inverse = copy.deepcopy(preflight)
    for node in ast.walk(inverse):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse: node.value = reverse[node.value]
    original_preflight = next(node for node in ast.parse(restore.SOURCE.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'preflight')
    check('Full original first-update restore preflight inverse AST exact', set(seams.values()) == {1}
        and ast.dump(inverse.body[0], include_attributes=False) == ast.dump(original_preflight, include_attributes=False))
    inverse = copy.deepcopy(repaired)
    for function in inverse.body:
        if isinstance(function, ast.FunctionDef):
            for index, node in enumerate(function.body):
                if ast.unparse(node) == 'learner = prepared_learner':
                    function.body[index] = ast.parse('import resum_grpo_training_native_value_v4 as learner').body[0]
    check('Full original fresh restore adapter/Adam/RNG/evaluate mechanics inverse AST exact',
        ast.dump(inverse, include_attributes=False) == ast.dump(original_tree, include_attributes=False))

    for module in (handoff, learning, restore):
        result = subprocess.run(['/usr/bin/python3', module.__file__], text=True, capture_output=True, timeout=30)
        check('Actual default-off CLI ' + Path(module.__file__).name, result.returncode == 0
            and json.loads(result.stdout)['GPU_calls'] == json.loads(result.stdout)['optimizer_steps'] == 0)
    check('All framework/model/HTTP/rollout modules absent', not any(name in sys.modules for name in
        ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')))
    print(json.dumps(dict(schema='grpo31_BASE_complete_K6_original_handoff_source_CPU_proof_v1', status='PASS',
        check_count=len(checks), checks=checks, actual_outcomes_or_native_payloads_read=False,
        original_169_export_20_seed1_64_binary_reward_and_remaining_prefix_96_checks_reused=True,
        actual_framework_import_or_CUDA_preflight_performed=False, new_learner_or_restore_GPU_admitted=False,
        passive_original_source_module_used_only_for_facade_binding=True, GPU_HTTP_framework_optimizer_calls=0,
        source_sha256={str(Path(path)): handoff.sha(path) for path in
            (Path(__file__), handoff.__file__, learning.__file__, restore.__file__, native_source, core_source, restore.SOURCE, learning.SOURCE,
             handoff.RECORDS, handoff.MATH, handoff.BINDER, fixture.__file__)},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)), indent=2, allow_nan=False))


if __name__ == '__main__': main()
