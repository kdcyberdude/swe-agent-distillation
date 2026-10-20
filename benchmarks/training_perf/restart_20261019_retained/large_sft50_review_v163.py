"""Record the grouped-recompute cost question before any new GPU admission."""
import hashlib,json,os,statistics
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
codec=A/'host_MLP_codec_readout_v1.json';proof=read(codec);assert proof['complete'] and not proof['passed']
assert proof['all_actual_full_tail_and_adversarial_words_exact'] and [row['layer'] for row in proof['cases']]==[0,1,2,3,5]
raw=sum(statistics.median(row['raw']['total_seconds']) for row in proof['cases'])*186
gap=read(A/'async_sustained_seed7_first_failure_v1.json')['partial_training']['additional_average_saving_needed_seconds']
gate_up_fraction=(21504+21504)/(21504+21504+5376);groups=5*186
group_source=H/'research/sft31-current-grouped-training-binding-resume-20261009-helper-v1.py';text=group_source.read_text()
assert "gate['group_shape']==up['group_shape']==(43008,5376)" in text
label='large-sft50-GPU2-current-kernel-profile-20261020-v1';job=Q/label
assert (job/'job.json').exists() and (A/'GPU2_kernel_profile_preflight_v1.json').exists()
watcher=Path('/proc/3420415');os.kill(3420415,0)
assert 'large_sft50_watch_GPU2_kernel_profile_v1.py' in (watcher/'cmdline').read_bytes().replace(b'\0',b' ').decode()
report=dict(schema='large_sft_first_principles_review_v163',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v162.json'),
    goal_status='active',current_goal_turn_classification='verified_wait_with_source_analysis',
    actual_trace=dict(job=ref(job/'job.json'),preflight=ref(A/'GPU2_kernel_profile_preflight_v1.json'),
        watcher=dict(PID=3420415,start_ticks=int((watcher/'stat').read_text().split()[21]),live_process_checked=True),
        launch_present=(job/'launch.json').exists(),receipt_present=(job/'receipt.json').exists(),
        same_original_preparer_session=62547,no_duplicate_GPU_experiment=True,FIFO_preserved=True),
    trace_analysis=dict(source=ref(H/'large_sft_fresh_GPU2_kernel_trace_analysis.py'),tests=ref(H/'test_large_sft_fresh_GPU2_kernel_trace_analysis.py'),
        CPU_tests='2passed0.29s',source_commit='bc8ad41a76c',actual_trace_not_yet_analyzed=True,
        scope='Unionkernel/copy/memsetintervalswithoutdoublecounting;CPU8packetwindowsandruntime/kernelcorrelations. Neitherbusytime,idlegaps,nornestedtimesumsproveusefulworkorrecoverablegain.'),
    read_only_graphics_evidence=ref(A/'graphics_owner_readonly_inspection_v1.json'),graphics_services_changed=False,
    grouped_recompute_question=dict(implemented=False,GPU_admitted=False,
        relevant_sources=[ref(group_source),ref(H/'large_sft_token_stage.py'),ref(H/'large_sft_local_token_layer.py')],
        mechanism='CurrentstagecachesfrozenO/gate/up/downoutputsandreplaysoriginalautogradnodes. Gate/upnativeforwardisone43008x5376group;assumingonefieldcostsoneindependentprojectioniswrong. AnyfuturecandidatewouldrecomputebothfrozenfieldswhilekeepingdownforrootlookaheadandkeepingLoRA/objective/VJPsemantics. Existingpristine-MLPreplaybypassessiblinggeneration/innercheckpoint;mustavoidaccidentaldoublegrouprecomputation.',
        actual_serial_raw_MLP_roundtrip_seconds_per_update=raw,gate_up_raw_byte_fraction=gate_up_fraction,
        proportional_byte_estimated_gate_up_roundtrip_seconds_per_update=raw*gate_up_fraction,
        required_update_saving_seconds=gap,full_groups_per_update=groups,
        hypothetical_max_group_recompute_seconds_if_both_copy_directions_removed=(raw*gate_up_fraction-gap)/groups,
        hypothetical_max_group_recompute_seconds_if_only_half_copy_cost_removed=(raw*gate_up_fraction/2-gap)/groups,
        assumptions='Byteproportionandhalf-directioncostareunverifiedsensitivityassumptions,NOTmeasuredgroupedGEMM/copycosts. FullroundtripcomponentserializesD2HandH2D;actualtrainingcanoverlapD2H,sofullroundtripsavingscannotbeclaimedcriticalpathgain. Theseceilingsarenothardwarebounds. Prefix/tailsnotcredited.',
        next_decision='Usependingactualtracegroupedforwardkernellaunchstrataandcopy/waitcostsfirst. DoNOTadmitnewrecomputekernel/capture/modelbasedonlyontheseestimates. Ifactualcostispromising,declareoriginalforwardbit/FP64,backward,partialdownlifetime,slots/memoryandtwo-updatequality/performancegatesbeforeGPUwork.'),
    historical_unique_CPU_tests=1220,
    remaining='Freshcontinuous600/alltenwindows/sameDRAM-PCIe-energy;matchedlongernativeheldoutseeds7/11;wholejobequivalentqualitytimeenergy. Originalunexpectedgraphicsownerisolationremainsunresolved;noautowhitelist/unrelatedservicechanges. Keepallfailuresandnecessaryinputs/endpoints;nofrozenmodelartifacts.',
    MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v163.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),live_watcher=3420415,
    proportional_roundtrip_recompute_ceiling_ms=1000*report['grouped_recompute_question']['hypothetical_max_group_recompute_seconds_if_both_copy_directions_removed'],
    half_copy_recompute_ceiling_ms=1000*report['grouped_recompute_question']['hypothetical_max_group_recompute_seconds_if_only_half_copy_cost_removed'],new_GPU_experiment_admitted=False)))
