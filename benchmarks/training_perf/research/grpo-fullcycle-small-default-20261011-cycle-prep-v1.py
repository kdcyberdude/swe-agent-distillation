"""CPU-only inverse/gate proof and inactive originalK6 typed32K preparation."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
os.sched_setaffinity(0, {43})
HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-small-default-20261011-'
began = time.monotonic()
entry_path = HERE / (PREFIX + 'cycle-entry-v1.py')
spec = importlib.util.spec_from_file_location('_small32K_cycle_CPU_prep', entry_path)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
inverses = []
for name, seams in (('e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py', entry.entry_seams()),
                    ('e2b_offpolicy_cycle_core_v2.py', entry.cycle_seams())):
    raw = entry.source(name)
    rendered = entry.transform(raw, seams)
    inverse = rendered
    for before, after in reversed(seams):
        assert inverse.count(after) == 1
        inverse = inverse.replace(after, before, 1)
    assert inverse == raw
    inverses.append({'source': str(HERE / name), 'seams': len(seams),
        'rendered_sha256': hashlib.sha256(rendered.encode()).hexdigest()})
old_admission = (HERE / 'e2b_offpolicy_admission_v1.py').read_text()
for before, after in (("packet['learner_sequence_max']==8192", "packet['learner_sequence_max']==32768"),
        ("len(segment['input_ids'])<=8192", "len(segment['input_ids'])<=32768"),
        ('bounded8192 learner required', 'separately qualified32K learner required'),
        ('Learner input exceeds diagnostic8192 ceiling', 'Learner input exceeds combined32768 ceiling')):
    assert old_admission.count(before) == 1
    assert after in entry_path.read_text()
# Typed new qualification functions are executed with explicit RAM-only review
# collaborators. These positive records are unit fixtures, never written APs.
binding_path = HERE / (PREFIX + 'tiled-binding-v1.py')
binding = {'actor_arithmetic_mode': entry.ACTOR_ARITHMETIC, 'learner_arithmetic_mode': entry.LEARNER_ARITHMETIC,
    'learner_sequence_max': 32768, 'source_path': str(binding_path),
    'source_sha256': hashlib.sha256(binding_path.read_bytes()).hexdigest(),
    'native_selected_score_and_original_GRPO_objective_retained': True,
    'CPU_file_export_and_fresh_reload_retained': True, 'direct_P2P_reload_qualified': False,
    'grader_image_id': 'sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a',
    'explicit_changes': ['B1single_document_structured_causal/window_mask', 'T2..32768tiled_attention_FWD/VJP',
        'actorv2/learnerv3_arithmetic_split', '32K_learner_cap_after_new_qualification',
        'resume_score_arithmetic_v3', 'current_strict_postpatch_setup_and_started_container_checks',
        'combined32K_context_budget_with_explicit_compaction/truncation_ledger']}
numerical_prep = json.loads((HERE / (PREFIX + 'numerical-global-PREP-v1.json')).read_text())
prep = {'learner_binding': binding, 'numerical_source_sha256': numerical_prep['source_sha256']}
packet = {'learner_binding': binding, 'learner_sequence_max': 32768,
    'identity': {'arithmetic_mode': entry.ACTOR_ARITHMETIC}}
authority = {'learner_binding': binding, 'root_tiled_numerical_review': 'numerical',
    'root_retained_short_learner_review': 'short', 'root32K_learner_fit_review': 'fit', 'current_task5_reference_review': 'grader'}
reviews = {
    'numerical': {'schema': 'small_GRPO32K_sparse_reference_root_review_v1', 'passed': True,
        'scopes': ['local', 'global'], 'same_represented_inputs_and_incoming': True,
        'native_and_candidate_strict_gates_passed': True, 'FP32_reference_resolution_accepted': True,
        'source_sha256': numerical_prep['source_sha256']},
    'short': {'schema': 'small_GRPO_tiled_retained_short_learner_root_review_v1', 'passed': True,
        'tokens': 8192, 'same_checkpoint_adapter_segment_action_mask_incoming': True,
        'native_and_candidate_selected_scores_and_all100_adapter_gradients_qualified': True,
        'learner_binding_sha256': binding['source_sha256']},
    'fit': {'schema': 'small_GRPO32K_tiled_fullpolicy_fit_root_review_v1', 'passed': True,
        'tokens': 32768, 'all100_adapter_gradients_finite_nonzero': True,
        'CPU_saved_activation_or_frozen_weight_offload': False, 'learner_binding_sha256': binding['source_sha256']},
    'grader': {'passed': True, 'status': 'CURRENT_ORIGINAL_TASK5_REFERENCE_BASELINE_RESET_ACTUAL_IMAGE_RESOURCE_CLEANUP_PASS',
        'reference_pytest_exit_code': 0, 'baseline_pytest_exit_code': 1, 'excluded_tests': [],
        'actual_current_grader_image': binding['grader_image_id']}}
entry.qualification_gate(packet, authority, prep, lambda ref: reviews[ref])
negative = 0
for key, value in (('learner_sequence_max', 8192),):
    wrong = copy.deepcopy(packet)
    wrong[key] = value
    try:
        entry.qualification_gate(wrong, authority, prep, lambda ref: reviews[ref])
    except ValueError:
        negative += 1
    else:
        raise AssertionError('Old8K accepted')
for review_name, field, value in (
        ('numerical', 'passed', False), ('numerical', 'FP32_reference_resolution_accepted', False),
        ('numerical', 'scopes', ['global']), ('numerical', 'source_sha256', {}),
        ('short', 'tokens', 8193), ('short', 'native_and_candidate_selected_scores_and_all100_adapter_gradients_qualified', False),
        ('short', 'same_checkpoint_adapter_segment_action_mask_incoming', False),
        ('fit', 'tokens', 8192), ('fit', 'CPU_saved_activation_or_frozen_weight_offload', True),
        ('fit', 'all100_adapter_gradients_finite_nonzero', False), ('fit', 'learner_binding_sha256', 'wrong'),
        ('grader', 'reference_pytest_exit_code', 1), ('grader', 'excluded_tests', ['target']),
        ('grader', 'actual_current_grader_image', 'different')):
    wrong = copy.deepcopy(reviews)
    wrong[review_name][field] = value
    try:
        entry.qualification_gate(packet, authority, prep, lambda ref: wrong[ref])
    except ValueError:
        negative += 1
    else:
        raise AssertionError('Missing qualification accepted')
try:
    entry.prepared({})
except ValueError:
    negative += 1
else:
    raise AssertionError('Defaultoff import accepted')
original_packet_path = HERE / 'e2b-grpo-eight-request-resume-20261008-packet-v1.json'
original = json.loads(original_packet_path.read_text())
assert original['task_id'] == 'fastapi_14301' and original['seeds'] == list(range(731731, 731737))
assert original['learner_sequence_max'] == 8192
source_map = dict(original['source_sha256'])
paths = [entry_path, HERE / (PREFIX + 'cycle-learner-v1.py'), Path(__file__).resolve(), binding_path,
    HERE / (PREFIX + 'source-proof-v1.py'), HERE / (PREFIX + 'source-proof-v1.json'),
    HERE / (PREFIX + 'numerical-worker-v1.py'), HERE / (PREFIX + 'numerical-prep-v1.py'),
    HERE / (PREFIX + 'numerical-proof-v1.json'),
    *[HERE / name for name in entry.PINS],
    HERE / 'grpo-32k-context-resume-20261011-budget-source-v1.py',
    HERE.parents[0] / 'context_contract.json',
    HERE / 'e2b-grpo-astra-original-cycle-independent-review-resume-20261011-root-runtime-closure-v3.json']
source_bytes = 0
for path in paths:
    raw = path.read_bytes()
    source_bytes += len(raw)
    source_map[str(path)] = hashlib.sha256(raw).hexdigest()
    if path.suffix == '.py':
        ast.parse(raw)
source_map.update(numerical_prep['source_sha256'])
assert source_bytes <= 32 * 2**20
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
preparation = {'schema': 'small_GRPO32K_tiled_full_cycle_source_preparation_v1',
    'original_packet': {'path': str(original_packet_path), 'bytes': original_packet_path.stat().st_size,
        'sha256': hashlib.sha256(original_packet_path.read_bytes()).hexdigest()},
    'source_sha256': source_map, 'learner_binding': binding,
    'numerical_source_sha256': numerical_prep['source_sha256'],
    'dispatch_allowed': False, 'source_review_passed': False, 'root_authorized_once': False,
    'required_new_root_reviews': ['root_tiled_numerical_review', 'root_retained_short_learner_review', 'root32K_learner_fit_review',
        'current_task5_reference_review', 'independent_source_review', 'root_reference_read_cost', 'current_content_join',
        'current_owner_review', 'current_density_reuse_review', 'current_interpreter_review'],
    'retained_task': {'number': 5, 'instance_id': 'fastapi_14301', 'seeds': original['seeds'],
        'K': 6, 'rollout_budget': original['rollout_budget'], 'original_objective': original['optimization_protocol'],
        'KL': 0, 'clip': .2, 'AdamW_lr': 1e-5, 'grad_norm_clip': 1., 'steps_per_nonzero_variance_group': 1,
        'zero_variance': 'honest0updates; consumedgroup recorded; noextraepisodes/syntheticrewards'},
    'resource_proposal': {'physical_GPUs': [0, 2], 'GPU6_excluded': True,
        'actor_GPU_MiB': 30000, 'learner_GPU_MiB': 22528, 'process_RAM_GiB': 56, 'owned_Docker_RAM_GiB': 8,
        'actor_CPU': list(range(8)), 'learner_CPU': list(range(8,12)), 'collector_parent_CPU': [12,13],
        'math_threads': 4, 'parent_seconds': 1200, 'actor_startup_seconds': 180,
        'episode_seconds': 120, 'update_seconds': 120, 'restore_seconds': 120,
        'bounds_unqualified_for32K': True, 'no_automatic_retry': True},
    'reference_read_lower_bound': {'unique_bytes': 1357667568, 'nine_process_distinct_bytes': 12219008112,
        'source': str(HERE / 'e2b-grpo-astra-original-cycle-root-handoff-resume-20261011-reference-inventory-v1.json'),
        'root_separate_cost_review_required': True},
    'first_unearned_gate': 'Both32Klocal/global operator numerical reviews; current capacity receipts alone do not grant accuracy.',
    'resident_cycle_blocker': 'Original export/resume copyadapterstoCPU; freshactor/learner reload basefromfiles. DirectP2P reload notimplemented.',
    'full_cycle_qualified': False, 'genuine_learner_update_earned': False, 'quality_qualified': False, 'MFU': None}
with (HERE / (PREFIX + 'cycle-preparation-v1.json')).open('x') as stream:
    json.dump(preparation, stream, indent=2)
    stream.write('\n')
proof = {'schema': 'small_GRPO32K_typed_fullcycle_CPU_source_proof_v1', 'passed': True,
    'source_review_passed': False, 'whole_source_inverses': inverses, 'typed_gate_negative_controls': negative,
    'gate_unit_fixtures_are_RAM_only_not_authority': True, 'actor_arithmetic_mode': entry.ACTOR_ARITHMETIC,
    'learner_arithmetic_mode': entry.LEARNER_ARITHMETIC, 'source_count': len(source_map),
    'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
    'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'distinct_added_source_bytes': source_bytes,
    'GPU_calls': 0, 'framework_imports': 0, 'model_header_tensor_DSO_payload_reads': 0,
    'actual_parent_collector_learner_and_resume_nested_runtime_executed': False,
    'dispatch_allowed': False, 'full_cycle_qualified': False, 'genuine_learner_update_earned': False}
with (HERE / (PREFIX + 'cycle-proof-v1.json')).open('x') as stream:
    json.dump(proof, stream, indent=2)
    stream.write('\n')
print(json.dumps(proof))
