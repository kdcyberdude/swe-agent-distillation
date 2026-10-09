"""Held exclusive hot7 original/mapped CPU-layout pair; no numerical imports."""
import ast
import contextlib
import copy
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_AS,(200*2**20,200*2**20));signal.alarm(110)
assert os.sched_getaffinity(0)=={47} and os.environ['CUDA_VISIBLE_DEVICES']==''
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
began=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-native-packed-backward-resume-20261008-host-layout-';STEM=PREFIX+'training-'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


worker_path=HERE/(STEM+'worker-v3.py');reader_path=HERE/(STEM+'readout-v3.py')
worker=load('held_hot7_mapped_layout_worker_source',worker_path)
reader=load('held_hot7_mapped_layout_reader_source',reader_path)
sha,read,write=worker.prior.sha,worker.prior.read,worker.prior.write
ref=lambda p:{'path':str(p),'sha256':sha(p)}
checks=[]
for name,function,routes in (
    ('GPU main',worker.ORIGINAL_MAIN,worker.MAIN_ROUTES),('GPU ancestor ownership',worker.ORIGINAL_QUEUED,worker.QUEUED_ROUTES),
    ('GPU admission',worker.ORIGINAL_ADMISSION,worker.ADMISSION_ROUTES),('CPU strict actual-job gate',reader.RAW_ACTUAL_JOB,reader.ACTUAL_JOB_ROUTES),
    ('CPU strict full-state pair',reader.RAW_PAIR,reader.PAIR_ROUTES),('CPU exact bindings',reader.ORIGINAL_BINDING,reader.BINDING_ROUTES),
    ('CPU reader admission',reader.ORIGINAL_MAIN,reader.MAIN_ROUTES)):
    original=inspect.getsource(function);changed=original
    for before,after,count in routes:
        assert changed.count(before)==count and after not in changed;changed=changed.replace(before,after)
    inverse=changed
    for before,after,count in reversed(routes):
        assert inverse.count(after)==count;inverse=inverse.replace(after,before)
    assert inverse==original and ast.dump(ast.parse(inverse))==ast.dump(ast.parse(original));checks.append(name+' exact source/AST inverse')
entry,output=worker.prepared(),reader.prepared()
for module in (entry,output):
    previous=sys.argv;sys.argv=['default-off'];capture=io.StringIO()
    try:
        with contextlib.redirect_stdout(capture):module.main()
    finally:sys.argv=previous
    assert json.loads(capture.getvalue())=={'status':'DEFAULT_OFF','GPU_calls':0}
checks.append('Both actual default-off parsers without framework imports')
for bad in (None,{'path':'/wrong-parent-validation','sha256':'0'*64}):
    try:worker.layout_validation_closure({'layout_validation_gate':bad})
    except (ValueError,RuntimeError):pass
    else:raise ValueError('Unearned parent validation was accepted')
checks.append('Missing/wrong shared parent validation rejected before model import')
assert not any(name.startswith(('torch','numpy','triton','safetensors','transformers')) for name in sys.modules)
old_path=HERE/'sft31-native-packed-backward-resume-20261008-fullhot7-preparation-v1.json';old=read(old_path)
old_cpu_path=HERE/'sft31-native-packed-backward-resume-20261008-fullhot7-readout-preparation-v1.json';old_cpu=read(old_cpu_path)
shared_path=worker.shared.PREP;shared=read(shared_path)
prep=copy.deepcopy(old)
cost=HERE/(STEM+'cost-decision-v3.json')
write(cost,{'schema':'hot7_original_vs_mapped_CPU_layout_one_update_cost_decision_v3',
    'decision':'Resolve actual whole-update/energy/host-cache benefit of exact mapped CPU layouts while keeping selected hot7 GPU retention identical in both arms.',
    'maximum_GPU_jobs':2,'warmups_each':1,'measured_updates_each':1,'worker_seconds_each':700,'queue_seconds_each':730,
    'GPU_pair_queue_ceiling_seconds':1460,'separate_shared_CPU_validation_queue_ceiling_seconds':120,
    'CPU_threads':24,'math_threads':4,'RAM_GiB':208,'GPUs':list(range(6)),
    'cheaper_evidence':'Actual240 native byte/layout build and subset lifecycle ABBA passed; only a controlled full six-rank FSDP update resolves storage benefit and coexistence.',
    'arithmetic_reference_policy':'Reuse qualified native GEMM/BF16 VJP/higher-precision references; all240 packed/scales represented values, order, dtype and layout bytes are exact. No arithmetic changed.',
    'six_update_quality':'The original six-update qualification remains separate and requires its own finite cost decision. One measured update admits no quality or hardware-limit claim.',
    'isolation':'Exclusive GPUs0–5 and original24CPU/208GiB; no concurrent diagnostics or services on experimental GPUs during the pair.',
    'on_failure':'Preserve first local error and stop; no cap/lifetime/objective/quality waiver.'})
prep.update(schema='held_sft31_hot7_mapped_CPU_layout_pair_preparation_v3',scope='Selected hot7 in both arms; original copied CPU layout versus exact mapped one-layer CPU layout.',
    decision=read(cost)['decision'],layout_manifest=shared['producer']['data_manifest'],layout_data_policy=shared['derived_data_policy'],
    layout_validation_gate=None,expected_layout_validation_result=shared['expected_result'],layout_cost_decision=ref(cost))
prep['budget'].update(worker_seconds=700,queue_seconds=730)
prep['queue_templates']={}
for arm in ('control','retain'):
    old_label='sft31_native_packed_backward_hot7_'+arm+'_resume_20261008_v1'
    template=copy.deepcopy(old['queue_templates'][old_label]);label='sft31_native_CPU_layout_hot7_'+arm+'_resume_20261008_v3'
    template.update(label=label,timeout_seconds=730,decision=prep['decision'])
    template['command']=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(worker_path),
        '--run','--plan',str(entry.ADMITTED),'--mode',arm,'--output','{output}']
    prep['queue_templates'][label]=template
    assert output.expected_binding(arm)=={'preparation':str(entry.PREP),'admitted_plan':str(entry.ADMITTED),
        'manifest':str(HERE/(STEM+arm+'-manifest-v3.json')),'job':str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label)}
checks.append('Exact protected future GPU/CPU source, arm, direct-torchrun and job bindings')
assert prep['worker_arguments']==old['worker_arguments'] and prep['protected_contract']==old['protected_contract'] and prep['fixture_sha256']==old['fixture_sha256']
assert {k:v for k,v in prep['budget'].items() if k not in ('worker_seconds','queue_seconds')}=={k:v for k,v in old['budget'].items() if k not in ('worker_seconds','queue_seconds')}
assert prep['hot_cache']==old['hot_cache']
checks.append('Original factory/assignment/Adam/masks/captures/resources and hot7/current-layer caps preserved')
prep['qualification_gates']['complete_update']='Both arms actual hot7 ledger904misses/48crosshits/two clears, all220 gradients/880state/parent ancestry; candidate225 one-layer mapping owners released and unchanged readonly versions/stats. Native hashes remain diagnostics.'
prep['qualification_gates']['performance']='Exclusive unprofiled hot7 original/mapped CPU-layout warmup+one complete measured update; parent full validation outside both measurements.'
prep['limitations'].append('Actual full240 producer/source/layout qualification does not qualify full-model training quality or establish a hardware ceiling. Parent validation gate remains unearned in held preparation.')
prep['root_layout_validation_admission']={'from':None,'to':'Exact expected_layout_validation_result path+actual SHA only after CLOSED0 original shared validation; archive its actual source/AP/manifest/launch/receipt/result closure.'}
sources={**old['source_sha256'],**shared['source_sha256'],**{str(p):sha(p) for p in
    (Path(__file__),worker_path,reader_path,old_path,old_cpu_path,shared_path,Path(worker.shared.__file__),Path(worker.layout.__file__),cost)}}
assert all(sha(path)==digest for path,digest in sources.items())
peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024;assert peak<=128*2**20
proof=HERE/(STEM+'source-proof-v3.json')
write(proof,{'schema':'hot7_mapped_layout_integration_source_and_binding_CPU_proof_v3','status':'PASS','checks':checks,
    'source_sha256':sources,'layout_arithmetic_reference_reused':True,'represented_native_packed_values_bytes_unchanged':True,
    'parent_validation_executed_by_this_source_proof':False,'actual_GPU_update_or_quality_qualified':False,
    'source_field_purposes':{'layout_manifest':'Pin exact immutable native240 groups; derived tensors remain model data.',
        'layout_data_policy':'Retain explicitly adopted original producer/stat/header/full-hash/readonly/lifetime contract.',
        'layout_validation_gate':'Require one earned shared full-payload validation before both arms without extra hashes in timing.',
        'CPU_input_storage_and_mapping_stats':'Distinguish actual control/candidate storage and retain one-layer alias/version/release evidence.',
        '700_730_cost':'Bound unchanged one-warmup/one-update scope with parent-validation/setup overhead; six-update quality remains separate.'},
    'resources':{'CPU':47,'math_threads':1,'RLIMIT_AS_bytes':200*2**20,'actual_VmHWM_bytes':peak,'seconds':time.monotonic()-began,'framework_GPU_Docker_calls':0}})
prep['source_sha256']={**sources,str(proof):sha(proof)};write(entry.PREP,prep)
for arm in ('control','retain'):
    label='sft31_native_CPU_layout_hot7_'+arm+'_resume_20261008_v3'
    write(HERE/(STEM+arm+'-manifest-preparation-v3.json'),{'status':'HELD','default_off':True,'dispatch_allowed':False,'GPU_preparation':ref(entry.PREP),
        'prospective_manifest':prep['queue_templates'][label],'root_mutations_allowed':{'default_off':[True,False],
            'source_sha256':'Exact admitted GPU plan.sources plus original fixture pins plus admitted GPU plan path+SHA'},'other_non_source_fields_unchanged':True})
cpu=copy.deepcopy(old_cpu);cpu.update(schema='held_hot7_mapped_layout_strict_CPU_readout_preparation_v3',expected_result=str(HERE/(STEM+'readout-result-v3.json')),
    decision='Only actual CLOSED0 matched hot7 pair: preserve original source/archive/ancestor/full-state/mask/cap gates and independently verify shared validation and mapped lifecycle. No quality promotion.')
cpu['command']=[x.replace('fullhot7-readout-v1.py','host-layout-training-readout-v3.py').replace('fullhot7-readout-preparation-v1.json','host-layout-training-readout-preparation-v3.json')
    .replace('fullhot7-readout-admitted-plan-v1.json','host-layout-training-readout-admitted-plan-v3.json').replace('fullhot7-readout-result-v1.json','host-layout-training-readout-result-v3.json') for x in old_cpu['command']]
cpu['source_sha256']={**old_cpu['source_sha256'],**prep['source_sha256'],str(entry.PREP):sha(entry.PREP)}
cpu_path=HERE/(STEM+'readout-preparation-v3.json');write(cpu_path,cpu)
freeze=HERE/(STEM+'source-freeze-v3.json')
write(freeze,{'status':'HELD','source_sha256':{str(p):sha(p) for p in (entry.PREP,cpu_path,worker_path,reader_path,proof,cost)},'root_dispatch_only':True})
signal.alarm(0)
print(json.dumps({'status':'HELD','GPU_preparation':ref(entry.PREP),'CPU_preparation':ref(cpu_path),'proof':ref(proof),'freeze':ref(freeze),'sourcepins':len(prep['source_sha256']),'actual_VmHWM_bytes':peak,'seconds':time.monotonic()-began}))
