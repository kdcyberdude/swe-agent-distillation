"""CPU-only concrete extension plan; no runtime/step/export/admission entry point."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
FULL_PACKET = LAB / 'reports/launch_qat_native_marlin_BASE_full_parent_v1_CPU_candidate.json'
FULL_SHA = '63a0a49e3f024a788e9601568d5e7f8843c5a99105c5d094d7e3a030e20857d4'
FULL_REVIEW = LAB / 'reports/qat_native_marlin_BASE_full_parent_v1_independent_source_review.json'
FULL_REVIEW_SHA = '356f0338fc014d025d30b2d2e2768ee3240a5f89bba881c845af64b4e0a1a5e6'
GROUP = LAB / 'experiments/FRESHHEADK6FASTAPI5BOOT3'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gpu_cost(hardware, seconds):
    """Reserved device-seconds by the actual six GPU models; no currency rates."""
    if not math.isfinite(seconds) or seconds <= 0: raise ValueError('Positive finite complete arm wall required')
    rows = hardware['gpus'][:6]
    if [row['index'] for row in rows] != list(range(6)): raise ValueError('Exact original six physical GPUs required')
    counts = {}
    for row in rows: counts[row['name']] = counts.get(row['name'], 0) + 1
    return {name: {'reserved_device_seconds': count * seconds,
        'reserved_device_hours': count * seconds / 3600, 'device_count': count}
        for name, count in sorted(counts.items())}


def build_plan(identifier):
    if not re.fullmatch(r'RESUMBASECYCLE[A-Z0-9]{1,32}', identifier): raise ValueError('Separate diagnostic namespace required')
    artifact = LAB / 'experiments' / identifier
    if artifact.exists(): raise ValueError('Create-only future diagnostic namespace already exists')
    if sha(FULL_PACKET) != FULL_SHA or sha(FULL_REVIEW) != FULL_REVIEW_SHA:
        raise ValueError('Exact independently reviewed full zero-step source prerequisite required')
    packet, review = json.loads(FULL_PACKET.read_text()), json.loads(FULL_REVIEW.read_text())
    if packet['CPU_checks_status'] != 'pass' or review['status'] != 'pass_CPU_source_scope_only':
        raise ValueError('Full zero-step CPU source review must pass')
    for relative, digest in packet['source_sha256'].items():
        if sha(ROOT / relative) != digest: raise ValueError('Frozen source changed: ' + relative)
    hardware = json.loads((LAB / 'inventory/hardware.json').read_text())
    paths = [GROUP / name for name in ('prepared_rollouts.json', 'preparation_proof.json',
        'manifest.json', 'complete_group_binding_v1.json', 'native_current_head_values_v1/native_current_values.json')]
    return {'kind': 'BASE_cache_matched_update_export_fresh_resume_cycle_extension_plan_v1',
        'status': 'CPU_plan_only_pending_actual_cache_qualification_and_new_runtime_source_review',
        'id': identifier, 'future_artifact_root': str(artifact), 'CUDA_initialized': False,
        'runtime_implemented': True, 'runtime_staged_separately_not_admitted_by_this_plan': True,
        'runtime_actions_performed': False, 'launch_admitted': False,
        'actual_optimizer_steps': 0, 'actual_exports': 0, 'actual_training_group_consumption': False,
        'actual_training_checkpoint_consumption': False, 'real_training_registry_mutation': False,
        'real_campaign_iteration_counter_mutation': False, 'end_to_end_half_elapsed_verified': False,
        'first_cycle_or_campaign_completion_receipt': False,
        'captured_workload': {'canonical_task_number': 5, 'task_id': 'fastapi_14301', 'iteration': 1,
            'policy_version': 'base', 'rollouts': 6, 'rewards': [1, 1, 0, 1, 0, 0],
            'calls': 144, 'actions': 61527, 'nonempty_intervals': 13, 'macro_rounds_per_rank': 24,
            'all_successes_and_failures': True, 'original_advantages_masks_native_values_denominators': 'unchanged',
            'maximum_combined_tokens': 8767, 'maximum_action_tokens': 2032,
            'source_sha256': {str(path.relative_to(ROOT)): sha(path) for path in paths}},
        'comparison': {'arms': ['baseline', 'whole_cpu_cache_short_local_head8'], 'runs_per_arm': 1,
            'historical_training_before_adapter_checksum': 'UNOBSERVED',
            'historical_4226_seconds_scope': 'Backward loop only; never the end-to-end comparator',
            'initialization_label': 'Two fresh actual seed7 factory25 reconstructions, checked equal to each other; no claim of observed historical before-state equality',
            'state_match': 'Baseline records every rank initial adapter SHA/empty AdamW plus actual post-init CPU/CUDA RNG. Candidate independently runs unchanged initializer, proves identical adapter/empty AdamW, then restores those pinned initial RNG snapshots before its audit/backward.',
            'backend': 'Both arms strict COMMON torch.use_deterministic_algorithms(True,warn_only=False), CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA; same original forced EFFICIENT_ATTENTION. Restore children use same setting.',
            'storage_difference': 'Existing whole CPU cache around candidate native audit/backward; exits before unchanged clip/sole AdamW/export/reload. Baseline and both fresh restores use original V4 storage.',
            'attention_difference': 'Candidate reviewed short local GQA2 head8 backward only; original V8 global/nonGQA2/>16384 fallback. Full144 model gradient equality is earned by this cycle before candidate step, not inferred from component proof. Restore original V8 configs before clip/step/export; both fresh resumes original V8.',
            'geometry': 'Original per-call/native masks/world6/FSDP61/head128/BF16 precision; no prefix/new dtype/packing/objective. Only local attention backward head batching differs as explicitly declared.',
            'full32k': 'Whole-cache diagnostic is restricted to this qualified short workload. Original32768 fallback/source/capacity proof unchanged; no COMMON32k integration claim.',
            'ordering_limit': 'Baseline first then candidate; OS/driver/allocator warmth and concurrent external CPU activity recorded. One matched pair only, no exhaustive repeats.'},
        'runtime_structure': {'owner': 'One fresh ROOT-owned coordinator systemd unit retains the six GPU lease, exact invocation/cgroup/mainPID/start and baseline memory.peak throughout both arms',
            'phases': ['baseline:update six fresh ranks', 'baseline:fresh resume six new ranks',
                'whole_cpu_cache_short_local_head8:update six fresh ranks', 'whole_cpu_cache_short_local_head8:fresh resume six new ranks'],
            'closure': 'Each torchrun/NCCL group must fully exit and all6 phase receipts pass before the next is spawned; every failure preserved, no synthetic terminal or retry based on rewards',
            'ownership_reuse': 'Generic owned_start/original_owner_gate are reusable with the coordinator as actual MainPID; require focused command/cgroup/pidfd/phase-child checks before runtime. Existing production launchers unchanged.',
            'candidate_memory': 'Same unit actual baseline update+freshresume memory.peak retained. Existing owner-bound memory gate adds six full prepared caches and checks160GiB budget,32GiB available reserve,192GiB memory.max/allrank MIN before allocating.',
            'proposed_bound': {'world_size': 6, 'CPU_threads': 24, 'memory_max_GiB': 192,
                'ports': [29804, 29805], 'timeout_seconds': 14400, 'disk_output_quota_GiB': 5,
                'physical_gpu_indices': list(range(6)), 'gpu_uuids': [row['uuid'] for row in hardware['gpus'][:6]]}},
        'minimal_new_runtime_leaves_after_qualification': [
            {'file': 'adapters/BASE_cache_matched_cycle_update_worker_v1.py',
                'reuse': ['qat_native_marlin_BASE_full_worker_v1.owned_start', 'load_initial_BASE',
                    'qat_native_marlin_BASE_full_comparison_v1.run_branch', 'resum_grpo_training_native_value_v4.guarded_optimizer_step',
                    'resum_grpo_training_native_value_v4.save_adapter', 'save_rank_state',
                    'benchmarks.resum_training._prepare_adapter_reload', 'verify_adapter_reload'],
                'new_logic': 'Separate diagnostic preflight, one arm, pinned initial-state snapshot, original gradient clip then unchanged guarded sole step, changed BF16 adapter requirement, original export/reload/state save/atomic publication, diagnostic envelope.'},
            {'file': 'adapters/BASE_cache_matched_cycle_restore_worker_v1.py',
                'reuse': ['resum_native_K6_restore_only_v2 effective restore body',
                    'resum_grpo_training_native_value_v4.restore_resume', 'k6_restore_only_v1.state_summary'],
                'new_logic': 'Separate diagnostic metadata preflight, no production registry/history adapter; unchanged actual fresh6 factory init/export load/evaluate/perturb/restore/exact adapter+AdamW+CPU/CUDA RNG+scores/frozen-base checks.'},
            {'file': 'orchestration/launch_BASE_cache_matched_cycle_parent_v1.py',
                'reuse': ['Existing ROOT live_preflight/launch_owned/pidfd/lease/resource helpers',
                    'BASE_cache_resolved_control_gate_v1.verify'],
                'new_logic': 'Reviewed current-boot full qualification gate, coordinator manifest, two arms/four child groups, monotonic whole-arm timers, actual all6 raw/exports/initial state hashes and GPU-model reserved seconds; create-only isolated records.'}],
        'sole_step_math_and_guard': {'gradient_norm': 'Original collective FP64 sum of actual local gradient squares, finite/allnamed/nonzero gate',
            'clip': 'Exact existing scale=min(1.,1./(norm+1e-6)); every actual gradient.mul_(scale)',
            'step': 'Unchanged V4 guarded_optimizer_step(policy,optimizer): _OPTIMIZER_STEPS==0, all144 real keys exactlyonce acrossall6, unchanged current adapter, original optimizer.step then count1',
            'AdamW': 'Unchanged original parameter groups/dtypes/defaults/LR1e-5; initially empty state; all6 final scalar step1 and nonempty exact restored tensor state',
            'export': 'Unchanged rank32/alpha64/dropout0/BF16 qv config and tensor checksum; require changed nonzero adapter; same original reload perturbation/output equality; physical optimizer/rng files from unchanged save_rank_state'},
        'diagnostic_envelope': {'namespace': 'RESUMBASECYCLE... only, separate arm subdirectories',
            'metadata_kind': 'BASE_cache_matched_cycle_diagnostic_state_v1', 'diagnostic_optimizer_updates': 1,
            'captured_prepared_sha_field': 'diagnostic_captured_prepared_sha256',
            'omit_production_fields': ['applied_prepared_sha256', 'updates_completed', 'production policy chain/admission registry record'],
            'purpose': 'Physical adapter/AdamW/RNG reuse with explicit diagnostic metadata. Original production verify_resume/restore/admission must reject it. No actual input consumed and no campaign iteration advanced.'},
        'required_before_runtime': ['Earn actual current-boot COMMON strict baseline0/baseline1/cache all6 control and ROOT verdict; preserve prior negative and unknown definitive cause',
            'No duplicate full254 zero-step runtime prerequisite: this matched-cycle successor directly earns full144/24 raw native objective/forward/all240/named gradients/memory, refuses candidate step on mismatch, then measures actual sole-step/export/fresh6resume',
            'Seal new diagnostic source closures; focused complete-group sole-step/no-second-step, isolated metadata/registry refusal, fresh6 exact restore, owner/phase closure and timer boundary checks',
            'Independent second look only on new stepping/export/restore/coordinator logic; reuse full254 and unchanged existing source reviews'],
        'timing_and_qualification': {'authoritative_clock': 'Coordinator time.monotonic_ns(), same one owner/unit and machine; all6 worker phase timings are explanatory',
            'arm_start': 'Immediately before spawning arm update torchrun; includes child startup and all preflight/model/base reads/factory initialization/initial snapshot I/O',
            'arm_stop': 'After update complete/atomic publication/process closure, fresh six-rank resume initialization/evaluation/perturb/full-state restore/equality checks/teardown and coordinator all6 payload hashes plus untimed arm completion marker write/close. Capture end monotonic timestamp only then; write the elapsed summary afterward and report its write overhead separately.',
            'must_include': ['Native preparation/full144call61527 strict audit and source checks', 'All24 real-call backward rounds',
                'Packed cache/output/adapter/optimizer/RNG hashes and matching-state checks', 'Original collective gradient norm/clip/sole AdamW',
                'Adapter+configuration+manifest export, same-process reload, six rank state saves/publication',
                'Fresh6 resume complete new model loads, all adapter/AdamW/RNG/scores/frozen-base verification', 'All diagnostic serialization/read/write/close and process teardown within arms'],
            'phase_fields': ['qualification_setup_seconds_shared', 'update_process_seconds', 'model_init_and_initial_state_seconds',
                'native_audit_seconds', 'backward_seconds', 'finite_norm_clip_step_seconds', 'export_reload_state_publication_seconds',
                'fresh_resume_process_seconds', 'fresh_resume_model_init_seconds', 'fresh_restore_and_checks_seconds',
                'coordinator_completion_hash_and_receipt_seconds', 'complete_arm_elapsed_seconds'],
            'shared_setup': 'Report coordinator/source-qualification setup separately, and once-per-arm charged elapsed as a conservative second view. Primary actual arm wall must not drop any arm init/export/restore work.',
            'cross_arm_checks': 'Require equal reconstructed initial adapter/optimizer/RNG and compare actual completed updated adapter tensor SHA, canonical AdamW state and final RNG states across arms. Report raw negative outcomes and fail qualification; never compare torch.save ZIP byte equality instead of tensor state.',
            'half_gate': 'Only after both actual complete arms pass: candidate_complete_arm_elapsed<=baseline_complete_arm_elapsed/2, with scope exactly captured-group training/update/export/reload/fresh6resume. Also report shared-startup-charged ratio.',
            'excluded_scope': 'Captured rollout generation/native actor startup/sync and future training iterations are outside this measured training cycle and cannot be inferred from it.',
            'derived_pipeline_cost': 'Separately add the pinned actual original collection wall2122.690619338 seconds identically to both observed training-arm times plus shared qualification setup; label this sum derived, not an observed whole pipeline timer. Serving sync remains excluded unless separately measured and source pinned.',
            'GPU_cost': 'For each actual complete arm, three5090 and three4090 reserved device-seconds/hours from the same owner wall. Also report full unit GPU lease duration/device-seconds including shared setup, inter-arm summaries and final closure, captured by ROOT owner watcher after MainPID exits. Attributed utilization samples kept separate. No monetary rates guessed.'},
        'source_prerequisite': {'full_packet': {'path': str(FULL_PACKET), 'sha256': FULL_SHA},
            'full_independent_review': {'path': str(FULL_REVIEW), 'sha256': FULL_REVIEW_SHA},
            'all254_existing_source_pins_verified_unchanged': True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', default='RESUMBASECYCLE1')
    print(json.dumps(build_plan(parser.parse_args().id), indent=2), flush=True)


if __name__ == '__main__': main()
