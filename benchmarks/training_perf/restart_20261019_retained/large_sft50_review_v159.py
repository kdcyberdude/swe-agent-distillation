"""Retain admitted common600, live bounded successors and whole-job energy readiness."""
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
job=Q/'large-sft50-async-sustained-seed7-20261020-v1';assert (job/'job.json').exists()
state={name:ref(job/name) for name in ('job.json','launch.json','receipt.json') if (job/name).is_file()}
helpers=['large_sft50_prepare_native_long_seed7_v1.py','large_sft50_watch_native_long_seed7_v1.py',
    'large_sft50_prepare_long_eval_seed7_v1.py','large_sft50_watch_long_eval_seed7_v1.py','large_sft50_chain_long_quality_seed7_v1.py',
    'large_sft50_prepare_async_sustained_seed11_v1.py','large_sft50_watch_async_sustained_seed11_v1.py',
    'large_sft50_prepare_native_long_seed11_v1.py','large_sft50_watch_native_long_seed11_v1.py',
    'large_sft50_prepare_long_eval_seed11_v1.py','large_sft50_watch_long_eval_seed11_v1.py','large_sft50_capture_whole_job_tails_v1.py']
report=dict(schema='large_sft_first_principles_review_v159',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v158.json'),
    goal_status='active',previous_goal_turn_classification='progress',current_goal_turn_classification='progress',
    sustained=dict(state=state,enqueued=True,preflight=ref(A/'async_sustained_seed7_preflight_v1.json'),
        preparer=process(2704788),watcher=process(2869551),tool_session=66194,
        status='192GiB admission guard cleared and existing FIFO preserved. At last queue inspection01:20UTC the older native MTP2 P32768 six-GPU workload still ran and this SFT job was first pending. Inspect own launch/receipt for current execution; do not infer running from enqueue.'),
    longer_seed7=dict(chain=process(2872852),chain_session=38113,start=ref(A/'long_quality_chain_seed7_start_v1.json'),
        policy='Wait for actual sustained GPU+deep-reader success; then admit exact actual12/13 native7 control and append zero-update retained candidate evaluation. New3300/3360/3390 native64GiB/80guard and600/630/660 eval64GiB/80guard. All original arithmetic/scorer/initialization/step/source checks preserved. Failed GPU/CPU reader stops chain; do not rerun successful GPU work.'),
    second_seed=dict(prepared_sources_only=True,GPU_admitted=False,
        policy='Seed11 sustained producer requires actual seed7 common600/source/counter/energy closure. Same1220/1280/1310/164trainer176queue192guard/all0-5/no6, both explicit initial adapter SHA audits. Seed11 native control additionally requires longer seed7 quality pass and exact actual seed11 updates. Seed7 native2 source/control reused only for recipe/performance budget, never claimed as a seed11 score. Second seed still needs execution/admission.'),
    whole_job_energy=dict(helper=ref(H/'large_sft_whole_job_energy.py'),tests=ref(H/'test_large_sft_whole_job_energy.py'),
        result='3passed0.27s',new_unique_tests=3,historical_unique_pytest_total=1199,monitor=process(2988074),monitor_session=16093,
        start=ref(A/'whole_job_tail_monitor_start_v1.json'),
        scope='One six-board NVML cumulative-energy snapshot after each of6 successful candidate/native/eval receipts acrossseeds7/11; localquiet60sreceiptpolling, bounded6h, noCUDAwork/GPU6/notifier. Endupper=innerjob_start_ns+ceil(controller_summary.seconds*1e9), conservativelyafteralltrainer/collectorworkbecausecontrollerbeganprecedesjob_start. Appendpostreceiptsampletobracketmissingtail;interveningotherworkonlywidensupperbound. Counterresets/bootmismatch/missingbracketsfail. Coversallworkexecutedbyeachcontroller; sumcandidatecoldtraining+separatecoldscoringversusnativecoldtraining+inlinequalityonlyaftermatchedequivalentquality. Queuewalltimeisseparate. Noactualwholejobenergyclaimyet.'),
    orchestration_sources=[ref(H/'restart_20261019_retained'/name) for name in helpers],
    remaining=['Close actual common600/alltenminutes/useful-work/DRAM/PCIe/energy','Close longer exact seed7 native quality pair',
        'Admit seed11 sustained and matched native/evaluation pair after prerequisites','Join actual whole-job equivalent-quality time and conservative energy for both seeds'],
    next='Poll only live own sessions at meaningful intervals. On current sustained success let native7/eval7 chain continue; prepare/admit seed11 with exact same runtime sources once seed7 full readout closes. Preserve all receipt/failure/source/payload bytes. Any reader-only issue gets CPU correction and new readout, no successful GPU repetition. No goal completion from50.20/50.30 short pilots.',
    MFU_qualified=False,training_quality_qualified=False,whole_job_equivalent_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v159.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),sustained_state=state,live_chain=report['longer_seed7']['chain']['live'],live_energy_monitor=report['whole_job_energy']['monitor']['live'],goal_status='active')))
