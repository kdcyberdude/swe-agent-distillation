"""Prepare a matching two-draft/current-M32 witness without changing existing sources."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT/'benchmarks/training_perf'
sys.path.insert(0,str(CODE))
from gpu_queue import validate
import inference_adk_qat_query5_policy as policy


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


def derive(source,target,replacements):
    original = source.read_text()
    text,counts = original,[]
    for before,after in replacements:
        count = text.count(before)
        assert count and after not in text,before
        text = text.replace(before,after)
        counts.append(count)
    inverse = text
    for (before,after),count in reversed(list(zip(replacements,counts,strict=True))):
        assert inverse.count(after)==count
        inverse = inverse.replace(after,before)
    assert inverse==original
    compile(text,str(target),'exec')
    if target.exists():
        assert target.read_text()==text,target
    else:
        with target.open('x') as stream:
            stream.write(text)
    return dict(source=str(source),source_sha256=sha(source),target=str(target),target_sha256=sha(target),
        exact_inverse=True,replacements=[dict(before=a,after=b,count=n) for (a,b),n in zip(replacements,counts,strict=True)])


def llm_binding(path):
    tree = ast.parse(path.read_text())
    worker = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='worker')
    llm = next(node for node in worker.body if isinstance(node,ast.Assign) and
        isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='LLM')
    namespace = dict(LLM=lambda **kwargs:kwargs,model=Path('/model'),assistant=Path('/reference/assistant'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[deepcopy(llm)],type_ignores=[])),
                 '<actual-paired-witness-LLM-binding>','exec'),namespace)
    return namespace['llm']


if __name__ == '__main__':
    current = BASE/'preparation/native_prefill32768_graph640_mem97_wm3_fd_v583'
    closed = read(current/'closed_audit_v583.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    prior = BASE/'preparation/mtp4_M32_joint_v301'
    oldspec = read(prior/'sm120_spec_v309.json')
    oldworker = CODE/'inference_adk_qat_mtp_prefill_witness.py'
    assert sha(oldworker)==oldspec['source_sha256'][str(oldworker)]
    worker = CODE/'inference_adk_qat_mtp2_prefill_witness.py'
    derivations = [derive(oldworker,worker,[('MTP4','MTP2'),
        ('Mtp4ObservedScheduler','MtpObservedScheduler'),('num_speculative_tokens=4','num_speculative_tokens=2'),
        ('draft_tokens=4','draft_tokens=2'),
        ('inference_adk_qat_mtp_prefill_worker.MtpPrefillWorkerExtension',
         'inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension')])]
    closure = BASE/'preparation/close_MTP2_M32_v502_cache.py'
    derivations.append(derive(BASE/'preparation/close_MTP4_M32_v310.py',closure,[
        ('MTP4','MTP2'),('mtp4_M32_joint_v301','MTP2_M32_current_v502_cache'),
        ('draft_tokens=4','draft_tokens=2'),("result['draft_tokens']==4","result['draft_tokens']==2"),
        ("'mtp4'","'mtp2'"),('_job_v309.json','_job.json'),('_spec_v309.json','_spec.json'),
        ('runs_MTP2_M32_paired_{arch}_v309','runs_MTP2_M32_paired_{arch}_v502_cache'),
        ('closed_audit_v310.json','closed_audit_v502_cache.json')]))
    write(HERE/'source_derivation.json',dict(passed=True,derivations=derivations,
        scope='Full byte inverses to the original paired full-model worker and independent CPU closure. '
              'Only matching native depth/scheduler, actual current composition class, report names and '
              'private namespaces differ. All five output/stop comparisons, exact cache/cursor/FLOP '
              'reconciliation, native runtime/source guards and negative outcomes remain.'))
    original_args,new_args = llm_binding(oldworker),llm_binding(worker)
    assert new_args['speculative_config']['num_speculative_tokens']==2
    assert new_args['scheduler_cls']=='inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    assert new_args['worker_extension_cls']=='inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension'
    inverse = deepcopy(new_args)
    inverse['speculative_config']['num_speculative_tokens']=4
    inverse['scheduler_cls']=original_args['scheduler_cls']
    inverse['worker_extension_cls']=original_args['worker_extension_cls']
    assert inverse==original_args
    calls = dict(native=0,prefill=0,query5=0)
    def native(**kwargs):
        calls['native'] += 1
        if kwargs['window_size']==(511,0):
            assert kwargs['seq_threshold_3D']==0
        return 'native'
    def denied(**kwargs):
        raise AssertionError('Two drafts must not select the five-query or prefill-only branch')
    routing = policy.wrap(native,denied,denied)
    for contexts in range(1,129):
        for maximum in (1,2,3):
            for window in ((-1,-1),(511,0)):
                assert routing(max_seqlen_q=maximum,seqused_k=[0]*contexts,window_size=window)=='native'
    assert calls['native']==768 and not routing.query5_selected_calls and not routing.selected_calls
    write(HERE/'CPU_binding_and_routing.json',dict(passed=True,actual_LLM_arguments=new_args,
        constructor_binding_exact_inverse=True,actual_q5_policy_native_routes=768,
        q5_policy_sha256=sha(Path(policy.__file__)),CUDA_initialized=False,
        scope='Actual constructor AST binding with only external LLM construction mocked; actual unchanged '
              'q5 policy routes all1..128context,1..3query global/local cases to native without CUDA. '
              'No model/GPU or output-quality result.'))
    prompt = BASE/'preparation/GPU_ngram_compatibility_v86/prompt.json'
    expected = 'a5dd0d30899d95656be6fca3a20e1f76ef7625489049e0ed697000c333eccc86'
    assert prompt.stat().st_size==127345 and sha(prompt)==expected
    runtime = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/MTP2_M32_current_v502_cache')
    runtime.mkdir(exist_ok=False)
    capture = runtime/'input'; capture.mkdir()
    shutil.copyfile(prompt,capture/'prompt.json')
    assert sha(capture/'prompt.json')==expected
    reference = Path(oldspec['reference'])
    settings = read(reference/'witness.json')
    assert settings['requests_file']=='prompt.json' and settings['requests_sha256']==expected
    write(HERE/'input_restoration.json',dict(passed=True,source=str(prompt),destination=str(capture/'prompt.json'),
        bytes=127345,sha256=expected,retired_original_path_recreated=False,
        original_reference_and_assistant_unchanged=True))
    sources = {}
    for path,digest in oldspec['source_sha256'].items():
        item = Path(path)
        if item.is_relative_to(CODE):
            assert sha(item)==digest,item
            sources[path]=digest
    current_spec = read(current/'run_spec.json')
    for name,digest in current_spec['prepared_sources_sha256'].items():
        if name.startswith('inference_adk_') and name.endswith('.py'):
            item = CODE/name
            assert sha(item)==digest,item
            sources[str(item)]=digest
    for name in ('inference_adk_qat_query5_policy.py','inference_adk_qat_query5_tile.py',
                 'inference_adk_qat_mtp_query5_worker.py'):
        assert str(CODE/name) in sources
    extra = [Path(__file__),worker,closure,CODE/'inference_adk_qat_mtp2_prefill_close.py',
        oldworker,BASE/'preparation/close_MTP4_M32_v310.py',BASE/'preparation/close_mtp4_positions_v280.py',
        HERE/'source_derivation.json',HERE/'CPU_binding_and_routing.json',HERE/'input_restoration.json',
        HERE/'README.md',prompt,current/'closed_audit_v583.json',
        BASE/'preparation/mtp_committed_positions_v255/closed_audit.json']
    for item in extra:
        sources[str(item)]=sha(item)
    inputs = [capture/'prompt.json',reference/'witness.json',Path(oldspec['model'])/'config.json']
    inputs += [reference/'assistant'/row['name'] for row in settings['assistant_files']]
    for item in inputs:
        sources[str(item)]=sha(item)
    assert settings['assistant_revision']=='2d874ef7d29f9a30599a1e4b3c1cbc9595f005df'
    for row in settings['assistant_files']:
        assert sources[str(reference/'assistant'/row['name'])]==row['sha256']
    paths = []
    for arch,gpu,cap in [('sm120',0,24576),('sm89',2,18432)]:
        spec = dict(gpu=gpu,model=oldspec['model'],capture=str(capture),reference=str(reference),
            work=str(runtime/f'paired_{arch}'),container=f'e2b-MTP2-M32-current-{arch}-v502-cache',source_sha256=sources)
        specpath = HERE/f'{arch}_spec.json'
        write(specpath,spec)
        local = {path:digest for path,digest in sources.items() if Path(path).is_relative_to(ROOT)}
        outside = {path:digest for path,digest in sources.items() if path not in local}
        job = dict(label=f'adk-e2b-qat-MTP2-current-M32-{arch}-20261020-v502-cache',kind='diagnostic',
            gpus=[gpu],cpu_threads=4,worker_threads=4,max_ram_gib=24,timeout_seconds=420,
            max_gpu_memory_mib={str(gpu):cap},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--spec',str(specpath),'--output','{output}'],
            source_sha256={**local,str(specpath):sha(specpath)},runtime_inputs_sha256=outside,
            decision='Matching nativeMTP2/currentM32+q5composition witness before considering a new ADK screen. '
                'Original five cases/emitted-ID/stop/cache/cursor/FLOP/runtime/source gates unchanged; native '
                'standard verification and originalQAT/BF16 target/assistant. Actual currentq5wrapper never '
                'selects1..3query decode in768CPU routes. Original127345-byte prompt restored byte exact fromGit '
                'to privateAlexinput; original reference/assistant unchanged. GPU'+str(gpu)+'only,4CPU/24GiBqueue/'
                '22GiBDocker/420s whole/380schild+20scleanup,24/18GiBdevice respectively, B12/P8192/.65KV/eager. '
                'Both attempts retained before independent CPU closure. No task accuracy, DP6/graph, MFU, '
                'power/bandwidth, serving promotion or automatic performance successor.')
        validate(job)
        jobpath = HERE/f'{arch}_job.json'
        write(jobpath,job)
        paths += [jobpath,specpath]
    pins = {path:digest for path,digest in sources.items() if Path(path).is_relative_to(ROOT)}
    pins.update({str(path):sha(path) for path in paths})
    close_job = dict(label='adk-e2b-qat-MTP2-current-M32-closure-CPU-20261020-v502-cache',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_mtp2_prefill_close.py'),
                 '--output','{output}'],source_sha256=pins,
        decision='After both exact GPU receipts terminal only. Retain both completed/partial/failed witnesses '
            'before fresh original five-case token/stop comparison and10-response cache/cursor/target-FLOP '
            'reconciliation. Actual runtime/source/sharing guards require two drafts. Full inverse to the '
            'original MTP4/M32 closure, no weakened numerical/quality test. CPU1/8GiB/300s, no GPU and no '
            'automatic six-GPU performance admission.')
    validate(close_job)
    write(HERE/'CPU_closure_job.json',close_job)
    print(json.dumps(dict(prepared=True,GPU_pins=len(job['source_sha256']),CPU_pins=len(pins),
        CPU_native_routes=768,original_prompt_restored=True,GPU_jobs_enqueued=0)))
