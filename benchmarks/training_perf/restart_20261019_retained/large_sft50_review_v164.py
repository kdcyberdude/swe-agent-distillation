"""Close the real kernel profile and fresh row release; bound the next cache fit."""
from datetime import datetime,timezone
import hashlib,json,statistics
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
profile=A/'GPU2_kernel_profile_readout_v1.json';model=read(profile);assert model['passed'] and model['instrumented_kernel_trace_closed'] and model['profile_excluded_from_performance_promotion']
pair=A/'GPU2_kernel_profile_CPU_closure_v1.json';parity=read(pair);assert parity['all18_owned_gradient_tensor_words_equal'] and parity['all880_endpoint_tensor_words_equal']
analysis=A/'GPU2_kernel_trace_analysis_v1.json';activity=read(analysis);ordered=A/'GPU2_ordered_Marlin_trace_v3.json';costs=read(ordered)
assert costs['Marlin_logical_calls']==8640 and costs['Marlin_bulk_and_tail_kernels']==8910 and len(costs['independent_CPU_dispatch_witnesses'])==8
embedding=A/'fresh_embedding_rows_readout_v1.json';proof=read(embedding);assert proof['passed'] and proof['all4531_native_scaled_rows_and_release_passed']
freed=proof['frozen_rows']['freed_logical_bytes'];assert freed==proof['frozen_rows']['measured_requested_byte_decrease_after_CUDA_join']==2767757824
directory=Q/'large-sft50-GPU2-current-kernel-profile-20261020-v1';GPU2=read(directory/'worker/rank2.result.json')
assert 'frozen_input_embedding_rows' not in GPU2 and GPU2['complete']
assert all(row['host']['3']['peak_live_slots']==40 for row in GPU2['overlap_lifetimes'])
values=1024*(21504*2+5376);max_record=2*values+4*(values//128);extra=max_record*40;scratch=128*2**20
prospective=GPU2['peak_GPU_allocated_bytes']+GPU2['external_KV_physical_bytes']+extra-freed+scratch
assert prospective<GPU2['effective_allocator_cap_bytes']
gateup=[row for row in costs['records'] if row['phase']=='F' and row['projection']=='gate_up' and row['rows']==1024]
assert len(gateup)==9 and all(row['calls']==186 for row in gateup)
report=dict(schema='large_sft_first_principles_review_v164',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v163.json'),
    goal_status='active',current_goal_turn_classification='progress',
    actual_profile=dict(readout=ref(profile),receipt=ref(directory/'receipt.json'),watcher=ref(A/'GPU2_kernel_profile_watcher_v1.json'),CPU_closure=ref(pair),
        whole_queue_job_seconds=model['whole_queue_job_seconds'],peak_trainer_RSS_GiB=model['peak_trainer_rss_GiB'],trace_bytes=model['GPU2_kernel_profile']['bytes'],
        all18_owned_gradients_and880_endpoint_words_exact_to_async_control=True,instrumented_timing_excluded_from_promotion=True,
        kernel_union_seconds=activity['activity_budget']['kernel_union_seconds'],memcpy_union_seconds=activity['activity_budget']['memcpy_union_seconds'],
        kernel_and_copy_union_seconds=activity['activity_budget']['kernel_and_memcpy_union_seconds'],device_activity_envelope_seconds=activity['activity_budget']['activity_envelope_seconds'],
        no_traced_device_activity_seconds=activity['no_traced_device_activity_within_envelope_seconds'],
        scope='SingleinstrumentedGPU2update,not600/allcards/trafficcounters/hardwarebound. Copieslargelyoverlapkernels;idleintervalsarenotautomaticallyrecoverable. Sourceworkerandalloriginaldiagnosticsretained;observerafterfirstupdaterestored.'),
    ordered_native_costs=dict(readout=ref(ordered),source_commit='6dd1826656f',CPU_tests='4passed0.18s',
        logical_calls=8640,bulk_and_tail_kernels=8910,CPU_witnesses=costs['independent_CPU_dispatch_witnesses'],
        native_full_gate_up_median_ms=statistics.median(row['median_us'] for row in gateup)/1000,
        post_last_GEMM_envelope_seconds=costs['all_post_last_GEMM_envelope_seconds'],
        rejected_CPU_attempts=[dict(cost_review=ref(A/f'GPU2_ordered_Marlin_CPU_cost_review_v{version}.json'),log=ref(A/f'GPU2_ordered_Marlin_trace_v{version}.log'),
            source=ref(A/f'research_sources/large_sft_fresh_GPU2_marlin_trace_v{version}_failed.py')) for version in (1,2)],
        correction='v1omitted270naturaltailcleanupkernels.v2incorrectlyassignedonecurrentQKVcallperbackwardlayer;actualKVlookaheadpreparespreviousfullblockbeforefreshcurrenttailandlaterreusescurrentbase. Currentmodelmatchesall8910M-blockvariantsandall8independentCPUdispatchwindows,including17calls/26kernelsforfirsttail. NoGPUrerunorgaterelaxation.'),
    decisions=dict(MLP_recompute_GPU_probe_admitted=False,post_Adam_guard_batch_GPU_probe_admitted=False,
        why='2.81msactualgroupedgate/upcostandunknownD2Hcriticality/overlappedcopiesdonotjustifyextracompute. Theentirepost-last-GEMMenvelopeis.591s,below1.899sgap,sooptimizingpost-Adamguardsalonecannotclosecurrentgap. Runtime-synchronizationsumsincludeGPUwaitsandcannotbeclaimedasCPUwaste.'),
    CPU_topology=ref(A/'CPU_topology_readonly_inspection_v1.json'),CPU_affinity_changed=False,
    graphics_inspection=ref(A/'graphics_owner_readonly_inspection_v1.json'),unrelated_services_changed=False,
    fresh_embedding_rows=dict(readout=ref(embedding),preflight=ref(A/'fresh_embedding_rows_preflight_v1.json'),watcher=ref(A/'fresh_embedding_rows_watcher_v1.json'),
        worker_source=ref(H/'large_sft_frozen_embedding_rows_probe.py'),helper=ref(H/'large_sft_frozen_embedding_rows.py'),
        helper_source_unchanged=True,native_scaled_BF16_words_exact=24358656,freed_requested_GPU_bytes=freed,
        whole_queue_job_seconds=proof['whole_queue_job_seconds'],peak_GPU_reserved_bytes=proof['peak_GPU_reserved_bytes'],peak_host_RSS_bytes=proof['peak_host_RSS_bytes'],
        CPU_tests='unchangedhelper3passed0.91s;freshreader2passed0.19s',reader_and_preparer_commits=['d9ef4c08887','c62035df599'],
        actual_model_memory_qualified=False,full_GPU5_head_qualification_required=True,training_updates=0,frozen_weights_exported=False),
    next_cache_fit=dict(implemented=False,GPU_admitted=False,
        candidate='FreshrowstorageonGPU2plusoneadditionalLOCALintegerMLPcacheatlayer3. GPU2sites4/6/7/8become3/4/6/7/8;allother31-cacheplacementsincludingglobal47unchanged,for32total. Keepglobal5rawtoavoidchangingglobal-cacheallowlist. Same6documents,originalobjective/nativeAVG6/clip/Adam,all220adapters/finite/SHA/18gradientfiles/880replicachecks,originalFP64-qualifiedkernelsand22/28GiBcaps. FullGPU5tiedLMheadmuststay262144x5376. NoCUPTIprofileinpilot.',
        actual_GPU2_peak_allocated_bytes=GPU2['peak_GPU_allocated_bytes'],actual_GPU2_peak_reserved_plus_external_bytes=GPU2['peak_Torch_reserved_plus_external_bytes'],
        actual_external_KV_bytes=GPU2['external_KV_physical_bytes'],fixed_live_packet_bound=40,
        max_integer_record_bytes_even_if_every_block_escapes=max_record,prospective_extra_record_bytes=extra,
        exact_embedding_release_bytes=freed,prospective_extra_scratch_allowance_bytes=scratch,
        conditional_live_bytes=prospective,unchanged_GPU2_cap_bytes=GPU2['effective_allocator_cap_bytes'],
        bound_scope='Conditionalallocationreview,NOTamodel/reserved-memoryqualification. Conservativelyadds40worst-caseintegerrecordswithint32maps,subtractsonlyactualconstantembeddingrelease,allows128MiBadditionaltemporaries;old/newrawversusdecodedfieldsliveinheritedsamecanonicalpath. Fragmentation/reservationsandlifetimesstillneedfreshmodelmeters. Emptycacheonlyaftersetuprowreleaseandbeforewarmup;neveralterliveworkersorcaps.',
        validation='CPUregressionsforactualexecution/scheduleGPU_MLPbindings,exactrowsetupandunchangedworker/updatebytecodefirst. Source-pinnewboundedtwo-updatefit/performancepilotwithoriginal720/780/810seconds164host/originalGPUcaps. Reusefreshrowword/releaseandoriginalinteger-codecproofs;actualmodelmustcloseallownersandoriginaldiagnosticsandcompareactual18gradients/880statewordsagainstcontrol. Cheapoperationcannotresolveallocatorfragmentation/end-to-endcopyoverlap. Freshsustainedadmissionneedsrobustperformanceevidence;shortabove50aloneisnotgoalcompletion.'),
    historical_unique_CPU_tests=1226,
    remaining='Freshcontinuous600/alltenwindows/sameDRAM-PCIe-energy;matchedlongernativeheldoutseeds7/11;wholejobequivalentqualitytimeenergy. Strictunexpectedgraphicsownerisolationunresolved;doNOTwhitelistormodifyGPU6servicewithoutauthorization. Oldlongerqualitytemplatesremaininactiveuntilretargetedtoactualnewclosedcandidate.',
    MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v164.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),embedding_release_GiB=freed/2**30,conditional_GPU2_live_GiB=prospective/2**30,
    model_memory_qualified=False,next_cache_layer=3,goal_status='active')))
