"""Prepare the original paired model/position witness at native draft depth one."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
CODE=ROOT/'benchmarks/training_perf'
PREP=BASE/'preparation/MTP1_M32_current_v502_cache'
PRIOR=BASE/'preparation/MTP2_M32_current_v502_cache'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/MTP1_M32_current_v502_cache')
sys.path.insert(0,str(CODE))
from gpu_queue import validate
from inference_adk_qat_mtp1_runtime import DERIVATIONS
import inference_adk_qat_query5_policy as policy


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


def main():
    PREP.mkdir(exist_ok=False)
    oldspec=read(PRIOR/'sm120_spec.json')
    source=CODE/'inference_adk_qat_mtp2_prefill_witness.py'
    assert sha(source)==oldspec['source_sha256'][str(source)]
    helper=BASE/'preparation/prepare_native_MTP2_current_v502_cache.py'
    ms=importlib.util.spec_from_file_location('matching_depth_source_derivation',helper)
    module=importlib.util.module_from_spec(ms);ms.loader.exec_module(module)
    worker=CODE/'inference_adk_qat_mtp1_prefill_witness.py'
    changes=[('MTP2','MTP1'),
        ('from inference_adk_qat_mtp_compatibility import validate_runtime','from inference_adk_qat_mtp1_runtime import validate_runtime'),
        ('from inference_adk_qat_mtp_positions_witness import active_view','from inference_adk_qat_mtp1_runtime import active_view'),
        ('inference_adk_qat_mtp_scheduler','inference_adk_qat_mtp1_scheduler'),
        ('MtpObservedScheduler','Mtp1ObservedScheduler'),
        ('num_speculative_tokens=2','num_speculative_tokens=1'),('draft_tokens=2','draft_tokens=1')]
    derivations=[module.derive(source,worker,changes)]
    closure=BASE/'preparation/close_MTP1_M32_v502_cache.py'
    derivations.append(module.derive(BASE/'preparation/close_MTP2_M32_v502_cache.py',closure,[
        ('MTP2','MTP1'),
        ('from inference_adk_qat_mtp_compatibility import validate_runtime','from inference_adk_qat_mtp1_runtime import validate_runtime'),
        ('draft_tokens=2','draft_tokens=1'),("result['draft_tokens']==2","result['draft_tokens']==1"),
        ("'mtp2'","'mtp1'"),('inference_adk_qat_mtp_scheduler.py','inference_adk_qat_mtp1_scheduler.py')]))
    wrapper=CODE/'inference_adk_qat_mtp1_prefill_close.py'
    derivations.append(module.derive(CODE/'inference_adk_qat_mtp2_prefill_close.py',wrapper,[
        ('two-draft','one-draft'),('MTP2','MTP1')]))
    write(PREP/'source_derivation.json',dict(passed=True,derivations=derivations,
        runtime_and_raw_ledger_AST_inverses=DERIVATIONS,
        original_five_cases_all_emitted_ID_stop_cache_cursor_and_FLOP_checks_preserved=True,
        native_proposer_standard_verifier_and_precision_unchanged=True))
    # Execute the actual constructor expression with only external LLM mocked.
    def binding(path):
        function=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='worker')
        assignment=next(n for n in function.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                        and ast.unparse(n.value.func)=='LLM')
        namespace=dict(LLM=lambda **kwargs:kwargs,model=Path('/model'),assistant=Path('/reference/assistant'))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[deepcopy(assignment)],type_ignores=[])),
                     '<matching-native-one-draft-LLM>','exec'),namespace)
        return namespace['llm']
    before,after=binding(source),binding(worker)
    assert after['speculative_config']['num_speculative_tokens']==1
    assert after['scheduler_cls']=='inference_adk_qat_mtp1_scheduler.Mtp1ObservedScheduler'
    inverse=deepcopy(after)
    inverse['speculative_config']['num_speculative_tokens']=2
    inverse['scheduler_cls']=before['scheduler_cls'];assert inverse==before
    count=0
    def native(**kwargs):
        nonlocal count
        count+=1
        if kwargs['window_size']==(511,0):assert kwargs['seq_threshold_3D']==0
        return 'native'
    def denied(**kwargs):raise AssertionError('One draft must not enter q5 or prefill-only decode')
    routing=policy.wrap(native,denied,denied)
    for contexts in range(1,129):
        for maximum in (1,2):
            for window in ((-1,-1),(511,0)):
                assert routing(max_seqlen_q=maximum,seqused_k=[0]*contexts,window_size=window)=='native'
    assert count==512 and not routing.selected_calls and not routing.query5_selected_calls
    write(PREP/'CPU_binding_and_routing.json',dict(passed=True,actual_LLM_arguments=after,
        exact_constructor_inverse=True,native_decode_routes=count,CUDA_initialized=False,
        actual_unchanged_q5_policy_sha256=sha(Path(policy.__file__))))
    (PREP/'README.md').write_text('# Matching native one-draft/M32 model and committed-position witness\n\n'
        'The query3 serving screen did not improve the clean best48.66..48.95%short-run MFU. Native one-draft '
        'paths exist in the pinned proposer; counter-based break-even requires measured round-cost savings, '
        'not an assumed gain. Qualify native one-draft runtime and accounting before any serving proposal.\n\n'
        'Use the exact current QAT/BF16 target, verified BF16 assistant, standard native verifier, '
        'V2/uni/async/eager/APC, original actor input, P8192/B12/.65KV/32768ceiling and current M32/local2D/q5 '
        'composition. Native/M32 phases preserve five original controls, emitted IDs/stops and cache/cursor/target-FLOP '
        'reconciliation for all10responses. Only native depth2->1 and its separate strict observer/runtime bridge differ. '
        'Original2/4guards and all native numerical sources remain unchanged.\n\n'
        'Each GPU0orGPU2 diagnostic uses4CPU/24GiBqueue/22GiBDocker,24/18GiBdevice respectively,420swhole '
        '(380schild+20scleanup). Queue order, leases and GPU6 exclusion remain. Preserve both terminal attempts '
        'before independent CPU1/8GiB/300s closure. No task accuracy, uniform32K occupancy, DP6/graph performance, '
        'MFU, power/bandwidth, equivalent-quality cost or automatic serving admission follows.\n')
    # Import the real native modules in the pinned image, with CUDA hidden.
    child="""import json,torch
import inference_adk_qat_mtp1_scheduler as scheduler
import inference_adk_qat_mtp1_runtime as runtime
import inference_adk_qat_mtp1_prefill_witness as witness
assert not torch.cuda.is_initialized()
scheduler.committed.validate_native()
for name in ('schedule','update_from_output'):
 assert getattr(scheduler.Mtp1ObservedScheduler,name) is getattr(scheduler.committed.SpecObservedScheduler,name)
assert scheduler.Mtp1ObservedScheduler.DRAFT_TOKENS==1
assert witness.validate_runtime is runtime.validate_runtime and witness.active_view is runtime.active_view
assert all(row['exact_original_AST_inverse'] for row in runtime.DERIVATIONS.values())
print(json.dumps(dict(passed=True,CUDA_initialized=torch.cuda.is_initialized(),native_hooks_inherited=True,
 derived_runtime_and_active_view_bound=True,torch_version=torch.__version__,derivations=runtime.DERIVATIONS)))
"""
    command=['docker','run','--rm','--pull=never','--runtime=runc','--network=none','--read-only',
        '--cap-drop=ALL','--cpus=1','--cpuset-cpus=26','--memory=2g','--memory-swap=2g','--pids-limit=128',
        '--tmpfs','/tmp:rw,size=128m','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1',
        '-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONPATH=/code',
        '--mount',f'type=bind,src={CODE},dst=/code,readonly','--entrypoint=/usr/bin/python3',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','-B','-c',child]
    started=time.monotonic();process=subprocess.run(command,capture_output=True,text=True,timeout=120)
    (PREP/'CPU_import_stdout.log').write_text(process.stdout);(PREP/'CPU_import_stderr.log').write_text(process.stderr)
    write(PREP/'CPU_import_launch.json',dict(command=command,exit_code=process.returncode,wall_seconds=time.monotonic()-started))
    process.check_returncode()
    rows=[json.loads(line) for line in process.stdout.splitlines() if line.startswith('{')]
    assert rows[-1]['passed'] and rows[-1]['CUDA_initialized'] is False
    write(PREP/'CPU_import.json',rows[-1])
    scheduler_receipt=BASE/'preparation/MTP1_native_feasibility_v502_cache/CPU_scheduler_regression.json'
    assert read(scheduler_receipt)['passed'] and read(scheduler_receipt)['tests']==14
    log=Path('/tmp/gemma-MTP1-runtime-tests-corrected.log');assert '11 passed' in log.read_text()
    shutil.copyfile(log,PREP/'CPU_runtime_tests.log')
    write(PREP/'CPU_runtime_tests.json',dict(passed=True,tests=11,source_sha256={str(CODE/name):sha(CODE/name)
        for name in ('inference_adk_qat_mtp1_runtime.py','test_inference_adk_qat_mtp1_runtime.py')},
        original_collection_failure_preserved=str(BASE/'preparation/MTP1_runtime_initial_failure_v502_cache')))
    prompt=BASE/'preparation/GPU_ngram_compatibility_v86/prompt.json'
    expected='a5dd0d30899d95656be6fca3a20e1f76ef7625489049e0ed697000c333eccc86'
    assert prompt.stat().st_size==127345 and sha(prompt)==expected
    RUNTIME.mkdir(exist_ok=False);capture=RUNTIME/'input';capture.mkdir();shutil.copyfile(prompt,capture/'prompt.json')
    assert sha(capture/'prompt.json')==expected
    sources={}
    for name,digest in oldspec['source_sha256'].items():
        if Path(name).is_relative_to(Path(oldspec['capture'])):continue
        assert sha(name)==digest,name
        sources[name]=digest
    for name in ('inference_adk_qat_mtp1_scheduler.py','inference_adk_qat_mtp1_runtime.py',
                 'test_inference_adk_qat_mtp1_scheduler.py','test_inference_adk_qat_mtp1_runtime.py'):
        sources[str(CODE/name)]=sha(CODE/name)
    extras=[Path(__file__),worker,closure,wrapper,helper,scheduler_receipt,capture/'prompt.json']
    extras += [p for p in PREP.rglob('*') if p.is_file()]
    sources.update({str(p):sha(p) for p in extras})
    local={p:d for p,d in sources.items() if Path(p).is_relative_to(ROOT)}
    outside={p:d for p,d in sources.items() if p not in local}
    paths=[]
    for arch,gpu,cap in [('sm120',0,24576),('sm89',2,18432)]:
        spec=dict(gpu=gpu,model=oldspec['model'],capture=str(capture),reference=oldspec['reference'],
            work=str(RUNTIME/f'paired_{arch}'),container=f'e2b-MTP1-M32-current-{arch}-v502-cache',source_sha256=sources)
        specpath=PREP/f'{arch}_spec.json';write(specpath,spec)
        job=dict(label=f'adk-e2b-qat-MTP1-current-M32-{arch}-20261020-v502-cache',kind='diagnostic',
            gpus=[gpu],cpu_threads=4,worker_threads=4,max_ram_gib=24,timeout_seconds=420,
            max_gpu_memory_mib={str(gpu):cap},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--spec',str(specpath),'--output','{output}'],
            source_sha256={**local,str(specpath):sha(specpath)},runtime_inputs_sha256=outside,
            decision=(PREP/'README.md').read_text())
        validate(job);jobpath=PREP/f'{arch}_job.json';write(jobpath,job);paths += [specpath,jobpath]
    pins={**local,**{str(p):sha(p) for p in paths}}
    close_job=dict(label='adk-e2b-qat-MTP1-current-M32-closure-CPU-20261020-v502-cache',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),'--output','{output}'],source_sha256=pins,
        decision='After both terminal matchingMTP1receipts only. Retain every outcome before independent original five-case '
            'emitted-ID/stop and10response cache/cursor/target-FLOP checks. Strict actual native1 runtime/source/sharing, '
            'precision and numerical guards remain. CPU1/8GiB/300s; no CUDA, graph/DP6, task-quality, MFU or automatic serving promotion.')
    validate(close_job);write(PREP/'CPU_closure_job.json',close_job)
    print(json.dumps(dict(prepared=True,GPU_source_pins=len(job['source_sha256']),CPU_source_pins=len(pins),
        actual_pinned_CPU_import_passed=True,native_routes=512,model_GPU_jobs_enqueued=0)))


if __name__=='__main__':main()
