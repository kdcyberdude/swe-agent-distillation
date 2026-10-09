"""Source-only fresh updated-policy actor/density handoff feasibility packet."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
LAB=ROOT/'grpo_workstation_lab'


def descriptor(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    candidate=HERE/'grpo31-base-remaining-K6-learner-resume-20261008-source-candidate-v1.json'
    update=HERE/'grpo31-base-remaining-K6-update-resume-20261008-held-v1.json'
    restore=HERE/'grpo31-base-remaining-K6-restore-resume-20261008-held-v1.json'
    learner=HERE/'grpo31_base_epoch_remaining_binder_learner_resume_20261008.py'
    update_spec=json.loads(update.read_text());command=update_spec['command_argv_template']
    expected_directory=command[command.index('--output')+1]
    expected_version=command[command.index('--next-policy-version')+1]
    paths=[Path(__file__),candidate,update,restore,learner]
    paths += [LAB/'orchestration'/name for name in (
        'resume_head_updated_acting_actor_parent_v1.py','resume_head_updated_acting_actor_parent_v2.py',
        'resume_head_updated_acting_actor_parent_v3.py','resume_head_acting_actor_parent_v1.py',
        'resume_head_acting_actor_parent_v2.py','resume_acting_actor_parent_v2.py',
        'resume_frozen_compactor_actor_parent_v1.py','resume_frozen_compactor_actor_parent_v2.py',
        'resume_frozen_compactor_actor_parent_v3.py','launch_postupdate27_parallel_parent_v1.py')]
    paths += [LAB/'adapters'/name for name in (
        'native_current_head_adapter_contract_v1.py','native_current_head_adapter_resident_v1.py',
        'native_current_head_adapter_capture_v1.py','native_current_head_policy_verify_v1.py',
        'native_current_head_verify_v1.py','native_current_head_verify_v2.py','native_current_head_capture_v1.py',
        'native_current_head_scheduler_finish_v1.py','postupdate27_resident_hook_v1.py',
        'native_current_density_probe_v1.py','resume_head_updated_acting_activation_site_v2/sitecustomize.py')]
    actor_tree=ast.parse((LAB/'orchestration/resume_head_updated_acting_actor_parent_v1.py').read_text())
    export_check=next(node for node in actor_tree.body if isinstance(node,ast.FunctionDef) and node.name=='verify_actual_export')
    imports=[node for node in ast.walk(export_check) if isinstance(node,ast.Import)]
    if not any(alias.name=='resum_grpo_training_native_value_v4' for node in imports for alias in node.names):
        raise ValueError('Original updated actor V4 admission seam changed')
    contract_tree=ast.parse((LAB/'adapters/native_current_head_adapter_contract_v1.py').read_text())
    seams=[node for node in ast.walk(contract_tree) if isinstance(node,ast.Call)
        and isinstance(node.func,ast.Attribute) and node.func.attr=='startswith'
        and len(node.args)==1 and isinstance(node.args[0],ast.Constant) and node.args[0].value=='resum_grpo_training_native_value_v']
    if len(seams)!=1:raise ValueError('Exact original exported contract kind guard changed')
    payload=dict(schema='grpo31_BASE_first_update_fresh_actor_density_handoff_held_v1',
        status='SOURCE_FEASIBILITY_ONLY_PENDING_ACTUAL_UPDATE_AND_EXACT_NEW_KIND_ADMISSION',
        default_off=True,dispatch_admitted=False,dispatch_ready=False,
        source_candidate=descriptor(candidate),held_update=descriptor(update),held_restore=descriptor(restore),
        source_sha256={str(path.relative_to(ROOT)):descriptor(path)['sha256'] for path in paths},
        source_inspection=dict(original_V4_actor_admission_seam_confirmed=True,original_export_kind_guard_confirmed=True,
            framework_imports=0,GPU_calls=0,HTTP_calls=0,future_export_directory_or_outcome_reads=0),
        expected_export=dict(directory=expected_directory,policy_version=expected_version,
            base_checkpoint_sha256='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20',
            contract_kind='grpo31_BASE_epoch_native_value_learner_resume_v1',
            expected_update_count=1,consumed_group_count=1,adapter_rank=32,adapter_alpha=64,
            adapter_dtype='bfloat16',target_modules=['q_proj','v_proj'],adapter_lora_id=1),
        late_bindings_after_actual_export=['Exact published directory plus all four export-file SHAs and tensor checkpoint',
            'Actual learner source candidate/review, real one-step result and source/lease closure',
            'Actual first-update six-rank fresh Adam/RNG restore result and unconsumed group history',
            'Fresh acting/summary identity, ports, exact build TMP, source-admitted manifests and owned launches'],
        proposed_original_native_service_geometry=dict(acting_PP_ranks_on_physical_GPUs=[0,1,5],
            frozen_summary_PP_ranks_on_physical_GPUs=[2,3,4],layers_per_rank=20,
            all_six_GPU_lease_required=True,GPU6_excluded=True,shared_base_checkpoint_unchanged=True,
            acting_actual_nonzero_adapter_required=True,frozen_summary_zero_adapter_required=True),
        prospective_resource_ceiling=dict(cpu_threads=21,host_RAM_GiB=144,queue_seconds=3600,
            controller_seconds=3500,two_service_seconds=3300,service_stop_seconds=30,
            controller_address_space_GiB=4,acting_RAM_GiB=64,frozen_summary_RAM_GiB=64,
            episode_RAM_GiB=4,Docker_RAM_GiB=8,
            admitted_now=False,current_updated_adapter_fit_qualified=False,
            original_actor_service_seconds=12000,original_unbounded_parent_reusable=False),
        exact_source_mismatches=[
            {'source':str(LAB/'orchestration/resume_head_updated_acting_actor_parent_v1.py'),
             'function':'verify_actual_export',
             'cause':'Imports old V4 learner/candidate and requires their exact contract/source closure.',
             'required_append_only_scope':'Bind new first-update learner CONTRACT and exact current candidate/review; retain every export/optimizer/RNG hash/immutability guard.'},
            {'source':str(LAB/'adapters/native_current_head_adapter_contract_v1.py'),
             'function':'_read_export_identity',
             'cause':'Original kind.startswith(resum_grpo_training_native_value_v) rejects the explicit new BASE-epoch learner kind.',
             'required_append_only_scope':'Allow only the exact independently admitted new kind and its original one-step/base/shape/finite/hash/history guards, propagated to actor runtime and CPU policy verifier.'},
            {'source':str(LAB/'orchestration/resume_head_acting_actor_parent_v2.py'),
             'function':'build',
             'cause':'Original 12000-second service lifetime exceeds3600-second queue bound.',
             'required_append_only_scope':'Reuse qualified original collection lifetime/owner/drain envelopes with a positively executed rebuilt manifest and full CLI/capacity routes.'}],
        original_density_verifier=str(LAB/'adapters/native_current_head_policy_verify_v1.py'),
        original_density_thresholds=dict(mean_abs=.02,max_abs=.10),
        required_actual_actor_evidence=['Current-boot immutable original BASE model receipt',
            'All3PP real owner/current boot/PID/start/invocation/cgroup and actual adapter load/request/native finish',
            'Each PP selected q/v A/B byte witness and actual request token mapping to nonzero adapter id1',
            'Original raw HTTP/request/response/P/T/actions/native terminal and source hashes',
            'Unchanged behavior q and independently scored original selected-action CURRENT p; strict .02mean/.10max per call',
            'All resident numeric rows/finite/VRAM margins, original full context capacity and launch-relative cleanup closure'],
        full_resident_weights_byte_equivalence_claim=False,
        independent_whole_policy_forward_qualified=False,SUMMARY_density_qualified=False,
        native_exact_backward_qualified=False,training_quality_qualified=False,full_cycle_admission=False,
        decision=('Only a genuine nonzero-variance complete K6 may precede a real one-step export; all equal rewards produce zero optimizer steps. '
            'Actual fresh actor/density evidence and fresh restore remain necessary before qualifying the whole training cycle. '
            'This held source packet schedules no launch and reads no future artifact.'))
    output=HERE/'grpo31-base-remaining-K6-fresh-actor-density-resume-20261008-held-v1.json'
    with output.open('x') as stream:stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(descriptor(output),indent=2))


if __name__=='__main__':main()
