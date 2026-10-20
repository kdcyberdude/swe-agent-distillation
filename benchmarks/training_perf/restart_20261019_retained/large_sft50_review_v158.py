"""Retain longer native/evaluation readiness while common600 awaits FIFO."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
job=Q/'large-sft50-async-sustained-seed7-20261020-v1';state={name:ref(job/name) for name in ('job.json','launch.json','receipt.json') if (job/name).is_file()}
modules=['large_sft_fresh_native_long_quality_run.py','large_sft_fresh_native_long_quality_readout.py','test_large_sft_fresh_native_long_quality.py',
    'large_sft_fresh_long_retained_quality.py','large_sft_fresh_long_retained_quality_readout.py','test_large_sft_fresh_long_retained_quality.py']
report=dict(schema='large_sft_first_principles_review_v158',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v157.json'),
    goal_status='active',current_goal_turn_classification='progress',
    sustained=dict(state=state,enqueued=(job/'job.json').is_file(),preparer_tool_session=66194,preparer_PID=2704788,
        preparation=ref(A/'large-sft50-async-sustained-seed7-20261020-v1.plan.json'),cost=ref(A/'async_sustained_seed7_cost_review_v1.json'),
        admission='Preparedsource/plan/costguardsallpassed. Quiet60s192GiBMemAvailableguardbeforeenqueue,max1800seconds;thenFIFO/no6. Lastadmissionsnapshot01:05UTCshowedexistingadk-e2b-qat-current-best-node-nsys5-fd4096-20261020-v597owningall0-5;~136GiBavailable,sorespectreservationandwait. DoNOTpreemptorreorder.'),
    longer_native_and_evaluation_CPU_readiness=dict(sources=[ref(H/name) for name in modules],
        tests=['nativeentry/reader2passed0.50s','retainednativeeval/actualstepseedpair3passed0.48s'],new_unique_tests=5,historical_unique_tests=1196,
        native_contract='Exactsameoriginalnativeworker/seededcheckpointinitializer/FSDP/AVG6/clip/Adam/scorer/export. Only12/13matchedactualendpoint+reviewedadmission3300worker3360controller3390queue64GiBhost. Actualnative2-updatepeak24.28GiB;fixedstateanddiagnosticmetadatajustifyprospective64butactualcapmustclose. Requiresclosedcandidatewithsameseedandactualstep;noGPUadmissionyet.',
        evaluation_contract='Sameoriginalretainedadapterrestoreandcommon-nativeforwardonlyscoring;zeroAdam/gradients/updates. Explicitseed7or11;64GiBhost/600worker630controller. Exact12/13sourceendpointrequirement. Paircomparesactualcompletedupdatesratherthancandidate20-updatecap;original44/23repo/2850targetqualitypolicyandscorerSHAsretained. NoevaluationGPUadmissionyet.'),
    next='Allowpreparedcommon600admission/watcher:1220/1280/1310seconds,164trainer176queue,all6original20mscountercollectorsandenergy. Inspectretainedfirstlocalfailureifany;CPUreaderfixmustnotrepeatGPUwork. Onceactualseed7candidateupdatesknown,prepareexplicitnative12/13costreview/rootUUID/plan/manifest/admission/watchandzero-updatecandidateevaluationwithbothpayloadpins. Thenmatchedseed11candidate/native/evaluationandexactcommonqualitycomparison. Finishwholejobtime/energyincludingdeferreddiagnostics;short50.20/50.30doesnotcompletegoal.',
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v158.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),sustained_state=state,longer_CPU_tests_passed=5,goal_status='active')))
