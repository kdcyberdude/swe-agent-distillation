"""Close the host-codec rejection and compare already saved service drift."""
import hashlib,json,statistics
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
codec=A/'host_MLP_codec_readout_v1.json';proof=read(codec);job=Q/'large-sft50-GPU2-host-MLP-codec-20261020-v1'
assert proof['complete'] and proof['all_actual_full_tail_and_adversarial_words_exact'] and not proof['passed']
assert read(job/'receipt.json')['exit_code']==read(A/'host_MLP_codec_watcher_v1.json')['reader_exit_code']==0
failure=A/'async_sustained_seed7_first_failure_v1.json';partial=read(failure)['partial_training']
assert proof['conditional_gain_after_tail_penalties']<partial['additional_average_saving_needed_seconds']
layout=A/'host_MLP_exponent_layout_review_v1.json';bytes_review=read(layout)
saved=1-bytes_review['best_per_record_bytes']/bytes_review['original_encoded_bytes'];assert 0<saved<.01
drift=[]
for rank in range(6):
    long_path=Q/f'large-sft50-async-sustained-seed7-20261020-v1/worker/rank{rank}.result.json'
    short_path=Q/f'large-sft50-async-completion-model-20261020-v1/worker/rank{rank}.result.json'
    long=read(long_path);short=read(short_path);rows=[]
    for label,result,updates in [('short',short,(1,2)),('partial_long',long,range(1,11))]:
        for repetition in updates:
            samples=result['stage_service_profiles'][repetition]['samples'];totals={}
            for phase in ('forward','backward'):
                selected=[s for s in samples if s['phase']==phase];assert len(selected)==192
                CPU=sum(s['CPU_stop_monotonic_seconds']-s['CPU_start_monotonic_seconds'] for s in selected)
                GPU=sum(s['CUDA_stream_span_seconds'] for s in selected)
                assert CPU>0 and GPU>0;totals[phase]=dict(CPU_in_call_seconds=CPU,CUDA_stream_span_seconds=GPU)
            rows.append(dict(cohort=label,repetition=repetition,phases=totals))
    def average(selected,phase,key):return statistics.mean(row['phases'][phase][key] for row in selected)
    groups={'short2':[row for row in rows if row['cohort']=='short'],
        'long_first2':[row for row in rows if row['cohort']=='partial_long' and row['repetition']<=2],
        'long_last3':[row for row in rows if row['cohort']=='partial_long' and row['repetition']>=8]}
    drift.append(dict(rank=rank,long=ref(long_path),short=ref(short_path),records=rows,
        means={name:{phase:{key:average(group,phase,key) for key in ('CPU_in_call_seconds','CUDA_stream_span_seconds')} for phase in ('forward','backward')} for name,group in groups.items()}))
profile_label='large-sft50-GPU2-current-kernel-profile-20261020-v1';plan=A/(profile_label+'.plan.json');manifest=A/(profile_label+'.manifest.json')
assert plan.exists() and manifest.exists();prepared=read(plan)
assert prepared['kernel_profile_policy']['rank']==2 and prepared['cost']==dict(worker_seconds=720,controller_seconds=780,host_max_ram_gib=164)
report=dict(schema='large_sft_first_principles_review_v162',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v161.json'),
    goal_status='active',current_goal_turn_classification='progress',
    host_codec=dict(readout=ref(codec),receipt=ref(job/'receipt.json'),watcher=ref(A/'host_MLP_codec_watcher_v1.json'),cost_review=ref(A/'host_MLP_codec_cost_review_v1.json'),
        all_full_tail_and_adversarial_words_exact=True,full_component_speedup=proof['full_component_speedup'],worst_full_case_cost_ratio=proof['worst_full_case_cost_ratio'],
        worst_early_down_read_cost_ratio=proof['worst_down_read_cost_ratio'],conditional_saving_seconds=proof['conditional_gain_after_tail_penalties'],
        required_saving_seconds=partial['additional_average_saving_needed_seconds'],standalone_gate_passed=False,model_integration_allowed=False,
        whole_queue_job_seconds=read(job/'receipt.json')['wall_seconds'],CPU_tests='5passed0.17s',source_commit='91307833f19',
        scope='MLP-onlysingle-current-streamcomponentdoesnotestablishmodeloverlap/lifetimes/MFU. Packingisbit-exactandfasterbutmissesdeclaredstandalonegapgate;donotretroactivelypromote.'),
    CPU_layout_review=dict(readout=ref(layout),optimistic_extra_packed_byte_saving_fraction=saved,new_codec_implemented=False,new_GPU_screen_justified=False),
    saved_service_drift=dict(records=drift,scope='CPUincalltimesandCUDAstreamspansoverlapandincludewaits/enqueue;neitheriskernel-onlyandmustnotbeadded. Differentjoblength/countersanduncontrolledclockdriftpreventcausalattribution. NoGPUrerun.'),
    next_trace=dict(plan=ref(plan),manifest=ref(manifest),cost_review=ref(A/'GPU2_kernel_profile_cost_review_v1.json'),
        CPU_tests='4passed1.19s',source_commit='280f0dc7a82',prepared=True,admission_present=(A/'GPU2_kernel_profile_admission_v1.json').exists(),
        GPU_receipt_present=(Q/profile_label/'receipt.json').exists(),preparer_session=62547,
        scope='OneGPU2first-measured-updateCUDAtracewith8doc2backwardCPUpackets;nochangedtraining/cache/diagnostics. Shapes/stack/memorydisabled. Bound720worker780controller810queue164host/originalcaps. Memoryadmission180GiB;preserveFIFO. Excludetimingfrompromotion.'),
    failed_sustained=ref(failure),best_closed_uninstrumented_short_MFU_percent=50.20128411615116,
    best_closed_completion_observed_short_MFU_percent=50.304021698482764,partial10_update_unqualified_MFU_percent=partial['unqualified_loop_MFU_percent'],
    historical_unique_CPU_tests=1218,
    remaining='Freshcontinuous600/alltenwindows/sameDRAM-PCIe-energy;matchedlongernativeheldoutseeds7/11;wholejobequivalentqualitytimeenergy. Strictunexpectedgraphicsownershipfailurestillunresolved;donotwhitelistorchangeunrelatedGPU6service. Oldlongerqualitytemplatesremaininactiveuntilretargetedtoanactualnewclosedcandidate.',
    MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v162.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),codec_standalone_passed=False,optimistic_extra_packed_saving_fraction=saved,goal_status='active')))
print(json.dumps([dict(rank=row['rank'],means=row['means']) for row in drift]))
