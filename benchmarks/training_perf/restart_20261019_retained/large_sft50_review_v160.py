"""Retain failed sustained ownership, performance gap and the bounded input successor."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
def read(p):return json.loads(Path(p).read_text())
def process(pid):
    path=Path(f'/proc/{pid}')
    if not path.exists():return dict(PID=pid,live=False)
    raw=(path/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=pid,live=True,state=raw[0],start_ticks=raw[19],command=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode())
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
failure=A/'async_sustained_seed7_first_failure_v1.json';failed=read(failure)
assert failed['partial_training']['completed_measured_updates']==10 and not failed['MFU_qualified']
directory=Q/'large-sft50-GPU2-host-MLP-capture-20261020-v1';state={n:ref(directory/n) for n in ('job.json','launch.json','receipt.json') if (directory/n).is_file()}
report=dict(schema='large_sft_first_principles_review_v160',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v159.json'),
    goal_status='active',previous_goal_turn_classification='progress',current_goal_turn_classification='progress',
    actual_sustained_failure=dict(readout=ref(failure),receipt=ref(Q/'large-sft50-async-sustained-seed7-20261020-v1/receipt.json'),
        first_local='GPU0CUPTIcollectorreportednewgraphicsownerPID7872andcapture_valid=False;controllerthenkilledtrainerandothercollectors. Noindependentrankmathfailureorworker/RAMdeadline. Allsixrankssaved10completedmeasuredrowsbutno600closure/finalstate.',
        owner='ComfyUIpython3insystem.slice/start_luxe_gpu_stack.service;CUDA_VISIBLE_DEVICES=6confirmedread-only. ThisdoesNOTproveCUDAcomputeonGPU0. Originalownershipguardremainsunchanged;unrelatedservicewasnotstoppedorreconfiguredorwhitelisted.',
        partial_unqualified_MFU=failed['partial_training']['unqualified_loop_MFU_percent'],additional_average_update_saving_needed_seconds=failed['partial_training']['additional_average_saving_needed_seconds'],
        qualification='Partial10-updateMFU48.26337776alsofailstarget. Counterimageslackfinalization;noqualifiedDRAM/PCIe/energyorhardwarelimitclaim. Preserveallpartialsource/gradient/counter/failurebytes. DoNOTrerunsamefull600configurationblindly.'),
    stopped_successors=dict(seed7_chain=ref(A/'long_quality_chain_seed7_terminal_v1.json'),native_or_eval_GPU_jobs_started=False,
        obsolete_tail_monitor_retirement=ref(A/'whole_job_tail_monitor_retired_v1.json'),
        requirement='Quality/wholejob/seed11templatesstillreferencefailedv1candidatepaths;retargettonewclosedpromisingcandidatewithsource/recipe/actual-stepjoinsbeforeadmission. DoNOTfabricatev1readoutorrelaxguards. Freshwhole-jobtailmonitorneedsactualnewlabels.'),
    CPU_progress=dict(reader_provenance_fix_commit='3e0b104a9ea',changed_quality_reader_cases='2passed3deselected0.52s(reusedcases,newsource-attributionassertions)',
        equivalent_quality_job_comparison=ref(H/'large_sft_fresh_long_job_comparison.py'),comparison_tests='7passed0.36s',
        scope='Futureconsumerkeepsfixedcanonicalseed7actual600>50,reportseachminuteandseed11performancehonestly,requiresactual12/13matchedqualityandstrict6counter/energycoverage;sumscandidatecompleteprocessstartup+training+separatescoringversusnativeinlinequalitycost. NoactualcombinedGPUclaim.',
        new_input_capture_tests='3passed0.43s',new_unique_tests_this_turn=10,historical_unique_pytest_total=1209),
    next_input_capture=dict(state=state,enqueued=(directory/'job.json').is_file(),preflight=ref(A/'host_MLP_capture_preflight_v1.json'),
        preparer=process(3225180),watcher=process(3225275),tool_session=3059,
        source=ref(H/'large_sft_fresh_host_MLP_capture.py'),reader=ref(H/'large_sft_fresh_host_MLP_capture_readout.py'),
        why='GPU2fiveexistingraw-hostMLPlayers0/1/2/3/5havegate/up/downfieldtransfers;existingGPUcacheintegercodecoperatesonotherlayers. Cost/compressioncannotbeassumedacrosslayers. Captureoneactualwarmdoc0first1024-rowrecordforeachwithoutchangingmath/caches/objective. About472.5MiBinputsonly,nofrozenweights. Same720/780/810/164GiB/26CPU2math/22-and28GPUcaps/all0-5exclusive/no6/180GiBadmissionguard. Alloriginal3finite/SHA/18gradfiles/880replicaendpointchecksretained. TimingEXCLUDEDfrompromotion.'),
    proposed_optimization=dict(implemented=False,operation_qualified=False,
        direction='ScreenlosslessintegerhostMLPstoragewithfallbacktorawwhenencodingexceedsexistingrawslotcapacity. Keeproot/Orawandpartiallookaheadreadsemantics. ExistingcodecencodeusesCPU.item();includeallencode/sync/D2H/H2D/partialdecodecost,notjustcompressionratio. Rawlookaheadreadsdownbeforegate/up,sofull-recordearlyH2Dmayregress;screenseparategate-upanddowngroups. Nochanged-modeladmissionuntilactual-inputbyte/event/tail/costgatespass. Preserveallstate/ownershipchecks and originalMFUdenominator.'),
    next='Awaitexactqueuedinputcapturethroughliveown60swatcher. OnGPU-success/CPU-readerfailurefixreaderonly. Thenboundedactual5inputintegercodeccopy-costcanary(all6reserved,physical2exec,zeroupdates)beforemodelintegration. Useactualbyte/costresultsandpartialcriticalpathgap1.899s;positive-tailgainsuncredited. Laterpromisingmodelmustgetfresh600/alltenwindows/DRAM/PCIe/energyandmatchedlongernativequalityseeds7/11+wholejobtimeenergy. Keepgoalactive.',
    MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v160.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),sustained_failed=True,partial_unqualified_MFU=report['actual_sustained_failure']['partial_unqualified_MFU'],input_capture_state=state,goal_status='active')))
