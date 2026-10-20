"""Retain the actual above50 pilots and exact outstanding sustained/quality work."""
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
plain=read(A/'async_model_readout_v1.json');observed=read(A/'async_completion_readout_v1.json');pair=read(A/'async_model_exact_control_pair_v1.json')
assert plain['passed'] and observed['passed'] and plain['measured_loop_MFU_percent']>50 and observed['measured_loop_MFU_percent']>50
assert pair['all18_owned_gradient_tensor_words_equal'] and pair['all880_endpoint_tensor_words_equal']
assert plain['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
assert observed['actual_packet_completion_GPU_execution_verified'] and observed['native_operation_coverage']['native_operation_bounds']==46092
composed=read(A/'composed_VJP_readout_v1.json');assert composed['complete'] and not composed['passed']
assert read(A/'async_diagnostics_witness_readout_v1.json')['all6_current_stream_snapshots_event_reads_SHA_and_files_verified']
job=Q/'large-sft50-async-sustained-seed7-20261020-v1'
state={name:ref(job/name) for name in ('job.json','launch.json','receipt.json') if (job/name).is_file()}
result=dict(schema='large_sft_first_principles_review_v157',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v156.json'),
    goal_status='active',current_goal_turn_classification='progress',
    rejected_composed_launches=dict(readout=ref(A/'composed_VJP_readout_v1.json'),passed=False,
        reason='All23actualinputsandFP64gatespass,butbestincrementalsaving.1981710757second/updateand1.03202943xaggregatecostmissboth.42442376secondtargetgapand1.05shortlist. NoGEMMvariantpromoted.'),
    asynchronous_diagnostics=dict(witness=ref(A/'async_diagnostics_witness_readout_v1.json'),model=ref(A/'async_model_readout_v1.json'),
        measured_loop_seconds=plain['measured_loop_seconds'],short_MFU_percent=plain['measured_loop_MFU_percent'],peak_host_GiB=plain['peak_trainer_rss_GiB'],
        whole_queue_job_seconds=plain['whole_queue_job_seconds'],scope='Twomeasuredrealupdatesafterwarmreset. Sameexactkernels/math;twoCPU-pinnedslots/currentstreamcopies/event-gatedowning-deviceCPUhashandfileworker. Alloriginalfinite/Adam/actualstep/SHA/change/owned-filechecksretained. NoGPUresidentclones/frozenweightexport.'),
    exact_preservation=dict(readout=ref(A/'async_model_exact_control_pair_v1.json'),all18_gradient_tensor_words_equal=True,all880_adapter_Adam_tensor_words_equal=True,
        previous_short_native_quality=ref(A/'GPU24_quality_readout_v1.json'),
        qualification='Originalseed7/update2heldoutqualitypassreusablebyexactendpointidentity;notlongerormultipleseedconvergence. SafetensorsfileSHAmaydifferviametadataordering;actualtensorwordscompared.',
        CPU_reader_failure=ref(A/'async_model_exact_control_pair_failure_v1.json'),
        correction='ScalarAdamstepsrequireflatteningbeforeuint8view. OriginalfailedCPUsource/exceptionretained;onlyCPUreaderrepeated,zeroGPUrerun.'),
    completion_pilot=dict(readout=ref(A/'async_completion_readout_v1.json'),measured_loop_seconds=observed['measured_loop_seconds'],
        short_MFU_percent=observed['measured_loop_MFU_percent'],peak_host_GiB=observed['peak_trainer_rss_GiB'],
        whole_queue_job_seconds=observed['whole_queue_job_seconds'],coverage=observed['native_operation_coverage'],
        qualification='Actualall6current-streampacketboundsandclosedobserverthreadsverified. 4620packets/46092nativeoperationboundsfor2updates;nohelper/replay/padcredit. Not600secondperformance/DRAM/PCIe/energy/longerquality.'),
    sustained=dict(state=state,prepared=True,enqueued=(job/'job.json').is_file(),preparer_tool_session=66194,
        plan=ref(A/'large-sft50-async-sustained-seed7-20261020-v1.plan.json'),cost_review=ref(A/'async_sustained_seed7_cost_review_v1.json'),
        contract='Firstcompletedall6commonpostwarm600seconds,max20updates;seed7exactCPU-auditall220initialbytes/all60scalars. Sameabove50mathandALLper-updatehash/finite/moment/ownedgradientchecks. 1220worker/1280controller/1310queue,164GiBtrainer/176queuewith6collectorallowance,192GiBMemAvailableguard. Original20msCUPTIcollector/strictreaderandall6readybeforerelease. Same600/alltenminutesnativeusefulwork,DRAM/PCIeandenergy. AppendFIFO/quiet60sreceiptwatcher/no6.'),
    CPU_validation=dict(new_unique_pytest_cases=15,historical_unique_pytest_total=1191,
        results=['asyncmodel4passed1.10s','variablelayout1passed.90s','completionmodel3passed.33s; changedadmission1passed2deselected.33s',
                 'longworker3passed.33s','longcontroller2passed.64s','longreader2passed.34s'],
        additional_component='Generalizeddeepreaderconsumedactualretainedsix-rank2-updatepayloadwithunchanged49.6010948485percentandalloriginalstoragechecks;notnewlongruntime/admission. Historical1191isnotafreshrerunsuite.'),
    outstanding=['Actual600secondreadout/counters/energyandalltenminuteMFUwindows','Matchedlongernativequalityatactualendpointforseeds7/11',
        'Whole-jobtimeandenergytoequivalentqualityincludingstartupanddeferreddiagnosticclosure'],
    next='Closeonesustainedrunthroughownquietwatcher. ReaderfailurealonegetsCPUfixwithretainedsources,notGPUrepeat. Ifperformance/counterlimitsfailretainfirstlocalfailureandderiveboundedfix. Matchactual12/13-updatecandidateendpointswithoriginalnativecontrolsandevaluatecommonnativeheldout44/23repos/2850targetsforseeds7/11. Joinwholejobenergy/timefairly. No50milestoneorgoalcompletionfromshortpilotsalone.',
    MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v157.json'
with path.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),short_MFU=plain['measured_loop_MFU_percent'],observed_short_MFU=observed['measured_loop_MFU_percent'],sustained_state=state,goal_status='active')))
