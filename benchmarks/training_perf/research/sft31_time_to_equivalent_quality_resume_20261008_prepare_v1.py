"""Source-only prespecification; no training/scoring/admission/queue actions."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOBS = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
OUTPUT = HERE/'sft31_time_to_equivalent_quality_resume_20261008-feasibility-v1.json'


def read(path):
    assert Path(path).stat().st_size < 8*2**20
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path); assert path.stat().st_size < 8*2**20
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20)); signal.alarm(110)
    assert list(os.sched_getaffinity(0)) == [46] and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    snapshot = HERE/'sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py'
    original = snapshot.read_text()
    assert 'not 1 <= args.repeats <= 12' in original and 'reset = not args.trajectory or repetition <= 1' in original
    assert 'optimizer = torch.optim.AdamW(parameters, lr=1e-5)' in original
    assert 'evaluate_quality("initial", optimizer)' in original and 'evaluate_quality(f"update{args.repeats}", optimizer)' in original
    assert original.count('score_local(policy, quality_fixture') == 1
    assert all(flag in original for flag in ('allow_tf32 = False','allow_bf16_reduced_precision_reduction = False','allow_fp16_reduced_precision_reduction = False'))
    # Execute the actual stdlib schedule on a labelled scalar fixture, not new training inputs.
    schedule_path = ROOT/'benchmarks/training_perf/varying_input.py'
    scope = {};exec(compile(schedule_path.read_text(),str(schedule_path),'exec'),scope)
    document = dict(format='sft_varying_batches_v1',batches=[])
    for i in range(6):
        document['batches'].append(dict(batch_index=i,global_input_tokens=12,global_target_tokens=6,
            examples=[dict(input_ids=[1,2],loss_start=1,target_tokens=1,source={'instance_id':f'scalar{i}_{rank}'}) for rank in range(6)]))
    schedule = scope['BatchSchedule'](document)
    grids = {n: schedule.scope(n)['measured_batch_indices'] for n in (6,8,10)}
    assert grids[6] == list(range(6)) and grids[8] == list(range(6))+[0,1] and grids[10] == list(range(6))+[0,1,2,3]
    selected = JOBS/'sft31_six_varying_quality_cached_v1_r6'
    mapped = JOBS/'sft31_native_CPU_layout_hot7_six_retain_resume_20261008_v1'
    legacy_job,legacy_receipt = read(selected/'job.json'),read(selected/'receipt.json')
    legacy,mapped_result = read(selected/'worker/result.json'),read(mapped/'worker/result.json')
    legacy_quality,mapped_quality = read(selected/'worker/quality.json'),read(mapped/'worker/quality.json')
    assert legacy_receipt['exit_code'] == 0 and read(mapped/'receipt.json')['exit_code'] == 0
    assert ref(ROOT/'benchmarks/training_perf/sft.py')['sha256'] == ref(snapshot)['sha256'] == 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746'
    six_path = HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-preparation-v1.json'
    six = read(six_path)
    quality_policy = six['original_quality_policy']
    assert quality_policy['real_tasks'] == 44 and quality_policy['repositories'] == 23 and quality_policy['margin_nats_per_token'] == .01
    assert quality_policy['paired_repository_bootstrap']['draws'] == 10000 and quality_policy['paired_repository_bootstrap']['seed'] == 7
    source_worker = HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-worker-v1.py'
    worker_text = source_worker.read_text()
    assert worker_text.count("stats['explicit_update_clears'] in (1,7)") == 1
    assert worker_text.count('if label == "initial":') == 1
    numeric = HERE/'sft_quality_nll_v1.py'
    numeric_text = numeric.read_text()
    assert 'state_digest(policy, optimizer)' in numeric_text and 'native_attention' in numeric_text
    historical_audit = HERE/'sft31-native-packed-backward-resume-20261008-host-layout-historical-quality-v4-audit-result-v1.json'
    # Only retained phase metadata is read; no model, tensor, output or reference array scan.
    setup = max(r['setup_energy']['seconds'] for r in mapped_result['per_rank'])
    warmup = max(max(r['rows'][0]['step_seconds'] for r in result['per_rank']) for result in (legacy,mapped_result))
    score_cap = max(row['energy']['seconds'] for quality in (legacy_quality,mapped_quality) for q in quality.values() for row in q['per_rank'])
    step_seconds = [max(r['rows'][i]['step_seconds'] for r in mapped_result['per_rank']) for i in range(1,7)]
    gap_per_update = max(0,(mapped_result['measured_loop']['seconds']-sum(step_seconds))/6)
    residual = max(read(job/'receipt.json')['wall_seconds']-sum((
        max(r['setup_energy']['seconds'] for r in result['per_rank']),
        max(r['rows'][0]['step_seconds'] for r in result['per_rank']),result['measured_loop']['seconds'],
        *[max(row['energy']['seconds'] for row in q['per_rank']) for q in quality.values()]))
        for job,result,quality in ((selected,legacy,legacy_quality),(mapped,mapped_result,mapped_quality)))
    projected_loops = {n:mapped_result['measured_loop']['seconds']+sum(step_seconds[:n-6])+(n-6)*gap_per_update for n in (8,10)}
    actual_J_per_update = mapped_result['measured_loop']['joules']/6
    resource_plan = dict(GPUs=list(range(6)),CPU_threads=24,math_threads_per_rank=4,host_RAM_GiB=208,
        GPU_memory_MiB=legacy_job['max_gpu_memory_mib'],worker_seconds=1200,queue_seconds=1230,
        exclusive_performance=True,physical_GPU6_excluded=True,output_disk_cap_GiB=5)
    initial_nll, target_nll = legacy_quality['initial']['score']['nll'],legacy_quality['update6']['score']['nll']
    assert initial_nll-target_nll > .01
    stage_sources = [Path(__file__),snapshot,ROOT/'benchmarks/training_perf/sft.py',schedule_path,numeric,
        HERE/'analyze_sft_quality_pair_v1.py',HERE/'analyze_sft_quality_pair_v2.py',source_worker,
        HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-readout-v2.py',six_path,
        HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-initial-reference-proof-v1.json',historical_audit]
    for job in (selected,mapped):stage_sources += [job/n for n in ('job.json','launch.json','receipt.json','worker/result.json','worker/quality.json')]
    result = dict(schema='held_original_31B_endpoint_time_to_quality_feasibility_v1',status='SOURCE_FEASIBLE_WITH_NEW_ENDPOINT_ADMISSION_AND_READER',
        default_off=True,dispatch_allowed=False,source_sha256={r['path']:r['sha256'] for r in map(ref,stage_sources)},
        decision='Observe whether mapped/hot7 at a prespecified later checkpoint reaches the original selected-six heldout target sooner and with less measured board energy. Neither convergence nor crossing is predicted.',
        original_six_result='Historical selected remains best. Mapped/hot7 six-endpoint failure against it is immutable; the local fresh-hot7 six comparison does not establish global equivalence.',
        staged_jobs=[dict(arm='fresh_original_selected6',updates=6,recipe_argv=legacy_job['command'][4:],resources=resource_plan),
            dict(arm='fresh_mapped_hot7_8',updates=8,source_basis=str(source_worker),resources=resource_plan),
            dict(arm='fresh_mapped_hot7_10',updates=10,source_basis=str(source_worker),resources=resource_plan,
                condition='Only if the prespecified checkpoint8 dual-reference quality/selection criterion does not qualify; never choose by rewards, reseed or modify the optimizer.')],
        endpoint_protocol=dict(warmup=1,measured_updates=[6,8,10],batch_indices=grids,
            original_initial_adapter_seed=7,reset_after_warmup=True,continuous_AdamW=True,learning_rate=1e-5,
            candidate_initial_and_final_NLL='Fresh original common-native evaluations at both endpoints; no inherited initial score in this experiment. The sealed reference remains an identity diagnostic.',
            checkpoints={'control':['initial','update6'],'candidate8':['initial','update8'],'candidate10':['initial','update10']},
            reason_for_separate_candidate_jobs='Preserves the original final-only NLL/cache/state/RNG and loop-energy protocol. No intermediate scorer/cache/allocation intervention in a continuing10-update trajectory.',
            original_sources_fixture_masks_precision_factory_assignment_preserved=True,intermediate_heldout_optimizer_feedback=False),
        quality=dict(fixture=quality_policy['fixture'],fixture_sha256=quality_policy['fixture_sha256'],real_tasks=44,repositories=23,
            physical_calls_per_checkpoint=48,padding_calls=4,target_tokens=2850,margin_nats_per_token=.01,
            historical_selected6_reference=ref(selected/'worker/quality.json'),historical_target_nll=target_nll,historical_point_target_with_margin=target_nll+.01,
            required_comparisons=['Candidate terminal checkpoint vs fresh original-selected6','Candidate terminal checkpoint vs frozen historical original-selected6'],
            original_gate='For each reference: point delta and unchanged original paired-repository bootstrap upper95 <=.01;10,000 draws/seed7.',
            checkpoint_selection_guard='Additionally require one-sided upper97.5 <=.01 against each reference for either of the two prespecified candidate checkpoints. Original95 results retained. This is a stricter two-look multiplicity guard using the same bootstrap draws, not a relaxed original criterion.',
            fresh_control_historical_comparison='Report before any promotion; if the original selected implementation itself fails its historical quality margin, global-best promotion stays held and runtime/protocol drift needs assessment.',
            crossing_scope='Observed qualified terminal8 or10 in independently initialized trials. No within-run crossing interpolation or8-to10 crossing interval, no training-seed confidence claim.'),
        prospective_source_seams=dict(original_selected6_control='New thin source/ancestor-lease facade around exact original sft.py argv; no hot7 or mapped methods. Preserve original selected GPU-only native prepared cache/host input layer cache.',
            mapped_candidates='New append-only identities/plans and --repeats8 or10. Keep original generated SFT arithmetic byte inverse; replace only initial-reference reuse with original QUALITY_SCORE and exact endpoint cache/event count.',
            exact_candidate_ledgers={n:dict(passes=n+1,explicit_update_clears=n+1,passed_backward_layer_releases=59*(n+1),
                actual_preparation_misses=452*(n+1),cross_layer_hits=24*(n+1),logical_H2D_input_bytes=31111299072*(n+1),
                scoring_clear_boundaries=[1,n+1],Adam_step=n,gradient_parameters=220,Adam_tensors=660,
                current_layer_byte_cap=306561024,hot_byte_cap=1960132608,extra_byte_cap=1653571584) for n in (8,10)},
            required_new_reader='Whitelisted6/8/10 endpoint protocol, full finite220/660 states, original fixture prefix/schedule/Adam, immutable cache/layout/ancestor/source/archive/caps/scorer restoration; numerical hashes remain diagnostics.',
            new_schema_fields_needed=['endpoint_updates: binds exact repeat/schedule/state/cache counts','terminal_reference_comparisons: distinguishes unequal-budget target assessment from original six criterion','prespecified_checkpoint_selection: prevents choosing a favorable checkpoint after scoring']),
        cost=dict(first_pair_queue_cap_seconds=2460,maximum_including_conditional10_queue_seconds=3690,
            control_actual_whole_seconds=legacy_receipt['wall_seconds'],mapped_actual_six_whole_seconds=read(mapped/'receipt.json')['wall_seconds'],
            mapped_setup_seconds=setup,conservative_warmup_seconds=warmup,original_max_NLL_seconds=score_cap,
            observed_max_export_bookkeeping_seconds=residual,candidate_planning_seconds={n:setup+warmup+loop+2*score_cap+residual for n,loop in projected_loops.items()},
            projected_training_loop_seconds=projected_loops,projected_training_loop_J={n:n*actual_J_per_update for n in (8,10)},
            projection_is_cost_only_not_convergence_or_speed_evidence=True,timeout='Retain failure and stop; no automatic time/resource/quality relaxation.'),
        actual_time_energy_contract=dict(training_loop='Use original initial/final-only measured-loop wall interval and all6 board Joules; no intermediate eval contamination.',
            stage_scope='Report setup, warmup, evaluation and original observed-stage energy sums separately; whole-job wall from actual queue receipt.',
            complete_worker_energy='Add source-bound before-framework/after-export per-rank BoardEnergy snapshots outside numerical/training intervals if the existing interface supports them. Without actual full interval, whole-worker Joules stay unknown; phase sums are not substituted.',
            promotion='Requires actual C0 complete/source-qualified jobs, observed original dual-reference quality, actual time/J comparison, root admission and separate longer/multi-seed qualification.'),
        resource_receipt=dict(CPU_affinity=[46],math_threads=1,AS_RSS_cap_bytes=128*2**20,
            actual_VmHWM_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-began),
        scalar_fixture_is_not_training=True,framework_GPU_Docker_network_calls=0,new_scoring_calls=0,new_model_or_tensor_payload_hashes=0,
        not_executable_or_admitted_yet='Cost/endpoint choice retained for root review. New facade/readout/source inverse and targeted CPU proofs must be completed before any GPU admission.')
    assert all(n not in sys.modules for n in ('torch','numpy','triton','safetensors'))
    assert result['resource_receipt']['actual_VmHWM_bytes'] <= 128*2**20
    with OUTPUT.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(status=result['status'],output=ref(OUTPUT),cost=result['cost'],resources=result['resource_receipt'])))


if __name__ == '__main__':main()
