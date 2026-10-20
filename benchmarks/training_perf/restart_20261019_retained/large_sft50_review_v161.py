"""Close actual host-MLP inputs and declare the next bounded byte/cost screen."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
capture=A/'host_MLP_capture_readout_v1.json';proof=read(capture)
assert proof['passed'] and proof['all5_actual_GPU2_raw_host_MLP_records_retained'] and proof['capture_excluded_from_performance_promotion']
assert proof['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
assert [row['layer'] for row in proof['host_MLP_inputs']]==[0,1,2,3,5]
directory=Q/'large-sft50-GPU2-host-MLP-capture-20261020-v1';assert read(directory/'receipt.json')['exit_code']==0
report=dict(schema='large_sft_first_principles_review_v161',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v160.json'),
    goal_status='active',current_goal_turn_classification='progress',
    actual_input_capture=dict(readout=ref(capture),receipt=ref(directory/'receipt.json'),watcher=ref(A/'host_MLP_capture_watcher_v1.json'),
        model_source=ref(H/'large_sft_fresh_host_MLP_capture.py'),reader_source=ref(H/'large_sft_fresh_host_MLP_capture_readout.py'),
        records=proof['host_MLP_inputs'],total_input_file_bytes=sum(Path(row['path']).stat().st_size for row in proof['host_MLP_inputs']),
        all_original_three_update_finite_Adam_SHA_gradient_replica_and_storage_checks_passed=True,
        peak_host_GiB=proof['peak_trainer_rss_GiB'],whole_queue_job_seconds=proof['whole_queue_job_seconds'],
        observed_instrumented_short_MFU=proof['measured_loop_MFU_percent'],performance_promotion_allowed=False,
        source_commit='51c32bac355',tool_session=3059,terminal=True,
        scope='FiveactualfiniteBF16gate/up/downrecords,oneperGPU2existingraw-hostlayer0/1/2/3/5atresetwarmdoc0first1024rows. About495MBtotalactivationfiles,nofrozenweights. Readerreturnsverifiedrepositoryaliasesforsourcepinsandpreservesproducerpaths. NoactualhostcodecchangeorMFUpromotion.'),
    failed_sustained=ref(A/'async_sustained_seed7_first_failure_v1.json'),
    next_operation=dict(implemented=False,GPU_admitted=False,
        prospective_bound='Standalone120worker150queue/8GiBGPU/8GiBhost/2CPU2math;reserveall0-5,execphysical2,zeroupdates/no6. Recordnewcostreview/actualresourceadmissionbeforeenqueue. Actualraw-vs-codeccoststillunknown.',
        inputs='Useall5closedactualrecordsaboveplusall6natural-tailprefixes396/357/468/398/334/413. Prefixvaluesareactualfull-packetvalues,notclaimedactualtailactivations;bitcodecpropertymustalsocoverall65536BF16bitpatterns/signedzero/NaNpayloads/escapes. NoFP-arithmeticchangeortolerantcomparison.',
        candidate='Keeporiginalintegercodecclassify/prefix/pack/decodeandsafefallbacktorawwhenencodedbytesexceedoriginalrawslotcapacity. Compareseparategate-upanddowngroups;theexistingrootlookaheadconsumesdownBEFOREgate/up,sotransferringwholeMLPearlycanregressdependencylatency. Includeallconcatenation,CPU.item/sync,encode,D2H,H2Dandpartialdecodecosts,notjustsizeordevicekernels. Boundpinnedbuffers;recordcurrent-streamorderingandhostreuseevents.',
        protocol='5x8eventtimingafterJIT/warmup;nativeandcandidateactualoutputwordsallexactforall5andtails;baselineexistingrawBF16copysemanticssame. Gateaggregatefullratio>=1.05,worstfullcandidate/native<=1.05,earlydownreadlatencycandidate/native<=1.05. Conditionalfullpacketcredits186perlayer;positive-tailgainsearnzeroandnegative-taildeltasmustsubtract. Requireconditionalgain>1.8989299987s/update(currentpartial48.263gap)beforechangedmodel. NoSFTusefulworkorMFUcreditforoperatorrepeats.',
        integration='Onlyafteroperationpasses:preserveoriginalrawroot/Oandlogicallease/cursor/ownershipchecks;placeintegerMLPpayloadswithinequivalentboundedCPUslots/fallbackraw,handlepartialdown/gate-upreadsandGPUtemporarylifetime. CPUtestsandfreshword/event/lifecyclecanarythenactual2-updategradient/state/memoryandtimingpilot. Nofull600rerununtilpromising.'),
    inactive_templates='Previouslongerquality/seed11/wholejobhelpersreferencefailedsustainedv1pathsandrequireexplicitretargetingtonewclosedcandidatebeforeuse. OldqualitychainstoppedwithoutGPUjobs;obsoleteenergy-tailmonitorretiredwithreceipt. Preserveeverything.',
    remaining='Freshqualified600/alltenwindows/sameDRAM-PCIe-energy;matchedlongernativeheldoutbothseeds7/11;complete-jobequivalentqualitytimeenergy. OriginalGPU0ComfyUIgraphicsisolationfailuremustnotbewhitelistedorignored. PhysicalGPU6/unrelatedservicesexcluded;respectFIFO.',
    historical_unique_CPU_tests=1209,MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v161.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),all5_actual_inputs_verified=True,input_bytes=report['actual_input_capture']['total_input_file_bytes'],capture_timing_promoted=False,goal_status='active')))
