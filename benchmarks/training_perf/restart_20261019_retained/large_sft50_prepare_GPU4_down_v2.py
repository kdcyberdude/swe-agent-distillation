"""Prepare corrected native tuple metadata for the failed warm capture."""
import hashlib,json,sys
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU4_down_capture as worker,large_sft_fresh_GPU4_down_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU4-down-capture-20261019-v2';control_label='large-sft50-GPU24-VJP-model-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json');control_readout=A/'GPU24_VJP_model_readout_v1.json'
proof=read(control_readout);assert proof['passed'] and proof['all_three_actual_updates_finite_and_identical_across_ranks']
plan=read(control_plan);worker.pilot.validate_plan(plan)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
decision='Retryfailedcaptureonly;noarithmeticchange. V1stoppedbeforefirstcaptureatlist(weight.shape)==spec.shapebecauseactualnativefactoryreturnsatupleandsavedJSONusesalist. Comparebothshapevaluesaslistswithoutchangingdimension/stride/finiteorotherguards;newCPUregressionusestheactualnativefactoryASTandverifiesoriginalmatrixresultidentity. PreserveallfailedV1receipts/sourcearchives/firstlocalrank4traceandsecondaryGloopeerclosures. Original164host/allGPUcapsand720worker780controller810queueunchanged. Prepareonly;noGPUadmission. Two-cardclosedloop49.601095percentstillmisses50by.4244seconds/updateandphysicalGPU4decoderpacketspans47.66-48.04secondsarelongest. Existing4090proofcoversonlyMLPgate/upandglobalQfrozenVJPs. DownprojectionhasdifferentK5376/N21504geometryand7uncapturedactualincomingmatrices;donotapplyalreadyqualifiedgate/upgeometryblindly. CheapestactualoperandcollectionpreservesthecompleteGPU24recipeandallupdates,merelysavesfirstfull1024rowGPU4downincomingaftertheunchangednativeTorchresultduringresetwarmuponly. Exactly7x1024x5376x2=77070336incomingpayloadbytesplusmetadata;nofrozenweights. EachtemporaryCPUcopy11MiBandfiniteboolscratchsmallrelativetomeasuredGPU4>2GiBheadroomandhost152.98/164GiB. Discardcapturetensorsaftereachfilewrite;retainonlymetadata. Original720worker780controller810queue164host26CPU2math0-5exclusive/no6/allcombinedGPUcapsunchanged. Noall-rankwaitwrapper,nooptimizercheckremoval,noarithmeticchange,noperformancepromotion. Beforeenqueue,reviewclosedquality/RTX5090screen,recordactualqueue/owners/leases/portsandMemAvailable>=180GiB/disk>=16GiB,preserveFIFO. FixedFP64and5x8costscreenwillprecedeanynewdowntiledispatch.'
cost=A/'GPU4_down_capture_cost_review_v2.json';write(cost,dict(decision=decision,control=ref(control_readout),new_incoming_payload_bytes=7*1024*5376*2,
    worker_seconds=720,controller_seconds=780,queue_seconds=810,host_GiB=164,original_arithmetic_and_bounds_unchanged=True,
    CPU_checks='original6checks plusnative_tuple_regression1passed1.13s',enqueued=False,GPU_admitted=False,MFU_qualified=False))
failed=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU4-down-capture-20261019-v1'
assert read(failed/'receipt.json')['exit_code']==1 and read(failed/'worker/rank4.result.json')['error'].startswith('AssertionError')
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,control_plan,control_readout,control/'job.json',control/'receipt.json',
    failed/'job.json',failed/'receipt.json',failed/'worker/summary.json',failed/'worker/rank4.result.json',
    H/'restart_20261019_retained/large_sft50_admit_GPU4_down_v2.py',H/'restart_20261019_retained/large_sft50_watch_GPU4_down_v2.py',
    H/'restart_20261019_retained/large_sft50_prepare_GPU4_down_operation_v2.py',
    H/'test_large_sft_fresh_GPU4_down_capture.py',H/'test_large_sft_fresh_GPU4_down_readout.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_GPU4_down_capture_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=decision,GPU24_VJP_control_plan=ref(control_plan),GPU24_VJP_control_readout=ref(control_readout),capture_actual_GPU4_down_VJP_incomings=True)
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=decision,source_sha256={**sources,str(path):sha(path)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'])
queue.validate(job);write(manifest,job)
prepared=A/'GPU4_down_capture_prepared_v2.json';write(prepared,dict(plan=ref(path),manifest=ref(manifest),cost_review=ref(cost),enqueued=False,GPU_admitted=False))
print(json.dumps(dict(prepared=ref(prepared),enqueued=False,GPU_admitted=False)))
