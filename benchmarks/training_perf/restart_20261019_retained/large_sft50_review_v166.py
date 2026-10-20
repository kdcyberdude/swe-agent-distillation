"""Close exact decode/reuse model evidence and identify the remaining stages."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
decode=A/'decode_v4_readout_v1.json';operation=read(decode);assert operation['passed'] and operation['all_decode_cost_gates_passed']
path=A/'decode_reuse_readout_v1.json';model=read(path);assert model['passed'] and model['all18_owned_gradient_words_exact'] and model['all880_endpoint_words_exact']
D=Q/'large-sft50-decode-reuse-model-20261020-v1';receipt=read(D/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
energy=A/'decode_reuse_energy_tail_v1.json';tail=read(energy);assert tail['job']==ref(D/'job.json') and len(tail['records'])==6
profiles=[]
for rank in range(6):
    result=read(D/f'worker/rank{rank}.result.json');row=Counter()
    for sample in result['stage_service_profiles'][-1]['samples']:row[sample['phase']]+=sample['CUDA_stream_span_seconds']
    profiles.append(dict(rank=rank,repetition=2,CUDA_packet_span_sums_seconds=dict(row),sum_seconds=sum(row.values()),
        peak_GPU_allocated_bytes=result['peak_GPU_allocated_bytes'],peak_GPU_reserved_bytes=result['peak_GPU_reserved_bytes']))
assert profiles[4]['sum_seconds']>profiles[0]['sum_seconds']>profiles[2]['sum_seconds']
prior_short=read(A/'async_completion_readout_v1.json')['measured_loop_MFU_percent']
prior_long=read(A/'async_sustained_seed7_first_failure_v1.json')['partial_training']['unqualified_loop_MFU_percent']
margin=50*prior_short/prior_long
report=dict(schema='large_sft_first_principles_review_v166',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v165.json'),
    goal_status='active',current_goal_turn_classification='progress',
    actual_decoder_operation=dict(readout=ref(decode),whole_queue_seconds=read(Q/'large-sft50-current-decode-v4-20261020-v1/receipt.json')['wall_seconds'],
        all65536_BF16_scale_words_all16_nibbles_grouped_offsets_native_CUDA_repack_and_actual_checkpoint_words_exact=True,
        costs=operation['costs'],CPU_tests='4unchanged_decoder/canary_checks_passed1.56s',no_model_or_MFU_admission_from_operation=True),
    actual_model=dict(readout=ref(path),receipt=ref(D/'receipt.json'),preflight=ref(A/'decode_reuse_preflight_v1.json'),watcher=ref(A/'decode_reuse_watcher_v1.json'),
        energy_tail=ref(energy),measured_loop_seconds=model['measured_loop_seconds'],measured_loop_MFU_percent=model['measured_loop_MFU_percent'],
        whole_queue_seconds=receipt['wall_seconds'],peak_trainer_RSS_GiB=model['peak_trainer_rss_GiB'],all18_actual_gradient_words_and880_endpoint_words_exact=True,
        original31_activation_cache_sites=True,all_original_finite_Adam_SHA_replica_packet_observer_and_owner_checks_retained=True,
        actual_GPU2_frozen_rows_release_bytes=2767757824,actual_GPU2_frozen_BF16_weight_residency=model['decoded_weight_residency'],
        actual_GPU2_lookahead=model['GPU2_host_field_lookahead'],full_GPU5_tied_head_retained=True,
        CPU_tests='13passed0.34s;3additional_actual_binding/reader_checks_passed0.33s',source_commit='cc40230d4c2',
        prior_short_MFU_percent=prior_short,short_endpoint_quality_reusable_by_exact_words=True,
        scope='Two measured updates only. Actual model fit and original state words pass; no continuous600, all-minute traffic/energy or longer quality claim.'),
    current_packet_profiles=profiles,profile_scope='CUDA event spans include CPU enqueue gaps and waits. They are scheduling evidence, not isolated kernel sums or proof of a hardware bottleneck.',
    sustained_decision=dict(admitted=False,prior_short_to_partial_long_empirical_margin_MFU=margin,
        why='New50.795 short is below52.115 empirical margin derived from prior50.304short/48.263partial-long. It improves the short control but is insufficient evidence to repeat expensive600 unchanged. Strict graphics-owner isolation remains unresolved.'),
    next_decision=dict(implemented=True,GPU_admitted=False,
        candidate='Same v4 decoder/row release/GPU2ten-weight retention/31activationcaches; add four exact frozen MLP matrices onGPU0 and eight onGPU4, the measured remaining slow stages. Enable the existing identical host lookahead on all ranks, using the original helper on0/1/3/4/5 and the GPU2 binding already closed in this model. No arithmetic or objective change. Per-card fresh live-byte bounds with192MiBlookahead/256MiBscratch and unchanged22/28GiBcaps precede one two-update exact-gradient/endpoint pilot.',
        CPU_tests='3passed0.34s; reuses unchanged16 guard/lifetime/reader checks without rerunning them'),
    graphics_readonly_followup=dict(installed_mediapipe_version='0.10.21',systemd_unit='start_luxe_gpu_stack.service',Type='oneshot',KillMode='control-group',MainPID=0,
        services_modified=False,signals_sent=False,
        primary_sources=['https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/mediapipe/gpu/gl_context_egl.cc','https://docs.mesa3d.org/envvars.html'],
        inference='InstalledversionupstreamuseseglGetDisplay(EGL_DEFAULT_DISPLAY), independently of CUDA_VISIBLE_DEVICES. Mesa documents software GL, but this has not been tested with the running application. Stopping the systemd unit would affect its full process group; no such change is admitted.'),
    historical_unique_CPU_tests=1249,remaining='Continuous600/alltenminutes/same-windowDRAM-PCIe-energy; matched longer native held-out seeds7/11; whole-job time/energy to equivalent quality.',
    MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
output=A/'first_principles_review_v166.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),short_MFU=model['measured_loop_MFU_percent'],all18_gradients_and880_state_words_exact=True,sustained_admitted=False,goal_status='active')))
