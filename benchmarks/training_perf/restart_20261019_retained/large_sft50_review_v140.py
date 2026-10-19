import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
source=A/'research_sources'/Path(__file__).name
with source.open('xb') as f:f.write(Path(__file__).read_bytes())
operation_path=A/'local_range_fresh_restart_operation_readout_v2.json';operation=read(operation_path)
decoder_path=A/'local_range_fresh_decoders_readout_v3.json';decoder=read(decoder_path)
work_path=A/'fresh_restart_useful_work_v1.json';work=read(work_path)
assert operation['complete'] and operation['complete_physical_GPUs']==[3,0]
assert decoder['complete'] and decoder['passed'] and decoder['decoder_only'] and not decoder['actual_wire_qualified']
assert work['useful_FLOPs_per_update']==29661715347275776
job=Q/'large-sft50-local-range-fresh-restart-20261019-v2';stages=Q/'large-sft50-local-range-fresh-decoders-20261019-v1'
captured=read(job/'worker/capture/result.json')
legacy=dict(Q='6571a36cd94392c57e405e06e6707077e3546b7c9da7860767fea557ee2782c2',K='f084c530e269ac169242a9d93a8eca7a2f2bf43cb46fb8700cf30b1b1fe20677',V='4d50f5938515359fc21d63dad082461a64eb822064b02b408a5ce81c6301b594')
assert {name:r['sha256'] for name,r in captured['tensors'].items()}==legacy
old_sha='cac30813149240a08db860f4d345ea390a5d437feb53d45b617a89e0ff652787';new=(H/'large_sft_local_range_qualification.py').read_text()
restored=new.replace("input_record=report[field];assert not Path(input_record['path']).is_symlink()","record=report[field];assert not Path(record['path']).is_symlink()",1).replace("assert sha(input_record['path'])==input_record['sha256']==plan['expected_represented_input_sha256'][key]","assert sha(record['path'])==record['sha256']==plan['expected_represented_input_sha256'][key]",1)
assert restored==(stages/'sources'/old_sha).read_text()
physical=[]
for card in (2,5):
    r=read(stages/f'worker/gpu{card}/result.json');assert r['complete'] and r['passed'] and len(r['checks'])==384
    physical.append(dict(physical_gpu=card,seconds=r['seconds'],packet_checks=len(r['checks']),LoRA_checks=sum(len(a['LoRA_parameter_checks']) for a in r['attempts']),
        peak_GPU_reserved_bytes=r['peak_GPU_reserved_bytes'],allocator_cap_bytes=r['allocator_cap_bytes'],local_binding=r['local_range_binding'],reference_binding=r['full_centered_reference_binding']))
d=dict(schema='large_sft_first_principles_review_v140',utc=datetime.now(timezone.utc).isoformat(),source=ref(source),previous_receipt=ref(H/'large_sft_review_v139_capture_scope_fix.json'),
    previous_goal_turn_classification='progress',current_goal_turn_classification='progress',goal_status='active',
    user_retirement_policy='Oldruntimeartifactsintentionallydeleted; userauthorizedfreshrestartandgoalcontinuation. No backupdependencyremains. Newmeasurementsseparatefromretiredhistorical47.9601shortpilot; no frozen-model exports.',
    fresh_useful_work=dict(receipt=ref(work_path),useful_FLOPs_per_update=work['useful_FLOPs_per_update'],strict50_mean_update_below_seconds=work['strict50_complete_loop_seconds_below'],
        source='Checkpointheaderandoriginal6naturaldocumentsreconstructedexactly;192830tokens/2027targets/rank32/43827200LoRAelements/410frozenprojectionmatrices. Replay/padding/unusedfirstinputVJPexcluded. Mathematicalcountnotcompletedwork.'),
    fresh_capture=dict(record=ref(job/'worker/capture/result.json'),all_QKV_sha256_match_retired_original=True,tensor_sha256=legacy,
        checkpoint_layer_scalar_sha256=captured['checkpoint_layer_scalars']['sha256'],all60_checkpoint_scalar_words=True,peak_GPU_reserved_bytes=captured['peak_GPU_reserved_bytes'],
        scope='ActualfirstdecoderQKVfromcheckpoint/doc2/seed7/zeroLoRAB; noinputgradient/modelupdate orweights export.'),
    fresh_operation=dict(readout=ref(operation_path),job=ref(job/'job.json'),receipt=ref(job/'receipt.json'),completion=ref(A/'local_range_fresh_restart_completion_v2.json'),
        worker_seconds=operation['worker_seconds'],whole_job_seconds=read(job/'receipt.json')['wall_seconds'],peak_CPU_RSS_bytes=operation['peak_CPU_RSS_bytes'],peak_GPU_reserved_bytes=operation['peak_GPU_reserved_bytes'],
        FP64=operation['FP64_forward'],all12_card_prefix_cases_passed=True,all32_packet_full_centered_vs_range_words_exact=True,
        complete_ring_speedup_ranges={str(card):[min(c['complete_ring_wall_speedup'] for c in operation['cases'] if c['physical_gpu']==card),max(c['complete_ring_wall_speedup'] for c in operation['cases'] if c['physical_gpu']==card)] for card in (3,0)},
        no_timed_JIT_or_lazy_load=True,final_loaded_variants_per_card=8,scope='Operationonly; sevenbalancedpairedwholeKVringvisits/sixprefixesofoneactual32212capture. NoSFTFLOPs/MFUcredit. FreshFP64Yall32heads/11positions/alllegalkeys;originalfinite/L2/excess/outlier/zero/singletongatesunchanged. Backward/globalunchanged.'),
    fresh_decoder=dict(readout=ref(decoder_path),receipt=ref(stages/'receipt.json'),completion=ref(A/'local_range_fresh_decoders_completion_v1.json'),whole_job_seconds=read(stages/'receipt.json')['wall_seconds'],
        cards=physical,total_packet_checks=768,total_LoRA_checks=144,actual_wire_qualified=False,
        scope='Canonical3localdecoders/shared40hostslots/rolling3visitswithotherdoclive/twoattempts; fullcenteredFWD+unchangednativeVJPreference. OriginalrepresentedinputhashesreproducedonceGPU2;GPU5wordcheckedthensymlinkedinputs. AllQKVlookahead/debug/reset/generation/codec/callback/source/resourceguardsverified. Executioncorrespondence, notidealwholemodelgradientortrainingqualityproof.'),
    CPU_reader_repairs=dict(operation_failed_log=ref(A/'local_range_fresh_restart_reader_v2.log'),
        operation_fix='Controllerpathcorrected;CPU-onlyRLIMIT_AS4->12GiBbecauseloadedTorchvirtualmappingsalreadyexceed4GiB. ExplicitreaderRSS<=4GiB;GPU/modelboundsunchanged. SuccessfulGPUrunnotrepeated.',
        decoder_failed_log=ref(A/'local_range_fresh_decoders_reader_v1.log'),decoder_correction=decoder['metadata_correction'],
        source_audit='Finaldecoderreaderv3usesexactimmutablequeuesources/plansandactualretainedtensorbytes. OriginalGPUreportsneverrewritten. GPU2local_range_operationfieldalonecorrectedinmemoryunderexactproducer/rawresultSHAguards.',
        producer_fix=dict(commit='a7c70cbd1fd',old_source_sha256=old_sha,current_source=ref(H/'large_sft_local_range_qualification.py'),exact_inverse_except_input_record_name=True,arithmetic_or_caps_changed=False)),
    CPU_validation=dict(new_unique_checks_this_turn=1,historical_unique_aggregate=1011,result='1passed0.16s,3unchangedcontrollerchecksdeselected',
        coverage='Executeactualproducerassignment/rebuiltinputcheck/report-updateASTwithrealinputfilehashes; operationreferencecannotbeshadowedbyinputmetadata. No fullaggregate/distributedrerun.'),
    next_work=dict(
        scheduling='Retiredfullmodel4608packetserviceprofileandchosenphasecompiledprogramcannotbereusedfromoldpaths. RebuildinitialfixedprogramusingmaintainedDAGplusexplicitproxycostscope, orfreshstagecosts; no fabricatedmeasuredprojection. Needfreshactualwholemodelserviceprofilebeforeperformanceclaims. STAGEScurrentnative31=(2,0,9),(0,9,21),(3,21,29),(1,29,41),(4,41,48),(5,48,60);GPU_MLP31fromlarge_sft_marlin_resident_pipeline.',
        lifetimes='Regenerateper-stageoperationsequence/hostslotand2048tokenKVpagecoloring. Sixdocs16pages each;16<=physicalbundles<=21;actualReplay.writeacquiresceil(start/2048)..ceil(end/2048), readrequiresallprefixkeys, retirefreesceil(start/2048)..ceil(end/2048)afterread-event. Hostblocksretireper1024BWD;contextscloseonlyBWDstart0. Executorneeds2or3allocatedcontexts. CPUdrainmustcomplete1920messages/2304computes;actualhostrelaytwo-passcanary3840receivedpackets/defaultNCCL/expandablebuffers/closedworkersstillrequired.',
        native_weight_proof='Currentselectedprepared-onlynative31usesMarlinweightdecode_v3;doNOTreopentherejectedoptionalBF16backward-residencycache. Itsold8-caseproofmetadataretired. RebuildonlyneededCPUgeometry/independentnativeCUDArepack+all65536scalewords/groupedoffsets/actualcheckpointlayer20gate+17QonGPU3/0andunchangedcostgates; existingprobe_v3currentlyreferencesretiredfailedancestor, sofreshmode mustavoidfakeoldadmissionswhilepreservingallactualgates. Original1GiBGPU/8GiBhost/120sworkerbound.',
        model='Legacyfullmodelvalidate_planrecursivelyreadsretiredcontrol/admissionfiles. Needself-containedfreshadmissionusingcurrentproofs/exactruntimecontract, neverfabricatehistoricalpasses. Preservemodelquantization/rank32/globalbatch6/2027targets/AVG6/clip1/AdamW1e-5/28and22GiBGPU/164GiBhost. UserpolicyfixedFP64+matchedheldoutqualityacrossseeds;normtrajectory5percentfailuresdiagnosticonly,finite/gradient/updateguardsremain. Firstboundedactualpilotthenfreshfull-DAGcostanalysis.',
        qualification='No freshfullmodelMFUyet. Sustained600s/alltenwindows/commonDRAM-PCIeandboardenergy,matchedlongqualityseeds7/11,andwhole-jobtime-energytoequivalentqualityremainrequired.'),
    resource_actions=dict(new_GPU_jobs_enqueued_this_turn=1,GPU_jobs_completed_with_successful_work=2,new_model_runs=0,new_model_exports=0,GPU_reruns_due_to_CPU_readers=0,retained_failures_deleted=False,
        FIFO_preserved=True,only_admission_completion_GPU_checks=True,all_own_watchers_and_sessions_terminal=True,driver_clock_NCCL_changes=False),
    MFU_qualified=False,training_quality_qualified=False)
out=A/'first_principles_review_v140.json'
with out.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=ref(out),goal_status='active',operation_speedups=d['fresh_operation']['complete_ring_speedup_ranges'],decoder_checks=[768,144],fresh_MFU_qualified=False)))
