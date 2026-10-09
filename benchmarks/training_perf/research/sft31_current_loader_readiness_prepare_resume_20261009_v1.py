"""Seal NEW full row-only loader and five earned-trace CPU extraction jobs."""
import ast
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
START = time.monotonic()


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def link(path): return {'path':str(path),'sha256':sha(path)}


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def CPU():
    return {'affinity':sorted(os.sched_getaffinity(0)),'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
        'RSS_HWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'seconds':time.monotonic()-START,'framework_imports':0,'GPU_calls':0,'actual_tensor_or_trace_payload_reads':0}


def local_import_closure(paths):
    """Pin local source dependencies statically; never execute model imports."""
    bases=[ROOT/'grpo_workstation_lab/adapters',ROOT/'benchmarks',HERE,HERE.parent]
    seen=set();todo=list(paths)
    while todo:
        path=Path(todo.pop()).resolve()
        if path in seen or path.suffix!='.py':continue
        require(path.stat().st_size<=4*2**20,'Bounded one local Python source')
        seen.add(path);tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                for base in bases:
                    candidate=base/(name.replace('.','/')+'.py')
                    if candidate.is_file():todo.append(candidate)
    return seen


def main():
    require(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        and resource.getrlimit(resource.RLIMIT_AS)[0]<=256*2**20,'Owned source-only CPU46 AS256MiB')
    sys.path.insert(0,str(HERE))
    worker_path=HERE/'sft31_row_only_full_init_worker_resume_20261009_v1.py'
    reader_path=HERE/'sft31_remaining_comm_args_reader_resume_20261009_v1.py'
    worker=load(worker_path,'held_full_row_loader');reader=load(reader_path,'held_remaining_comm_reader')
    facade=load(HERE/'sft31_row_first_loader_facade_resume_20261009_v1.py','held_original_row_facade')
    original=facade.ORIGINAL.read_text();require(hashlib.sha256(original.encode()).hexdigest()==facade.ORIGINAL_SHA,'Exact current initializer')
    node=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='init_policy')
    init=ast.get_source_segment(original,node)+'\n';changed=facade.initializer_source(init)
    require(changed.replace(facade.AFTER,facade.BEFORE,1)==init,'Full original initializer inverse')
    for path in (worker_path,reader_path):compile(path.read_text(),str(path),'exec')
    require('torch' not in sys.modules,'Source preparation imported framework')
    # Module default-off paths execute no framework/cuda/trace work.
    old=sys.argv
    for module in (worker,reader):
        sys.argv=[module.__file__];module.main()
    sys.argv=old
    original_reader=load(reader.ORIGINAL,'earned_original_scalar_reader')
    require(sha(reader.ORIGINAL)==reader.ORIGINAL_SHA,'Exact earned original rank0 scalar source')
    event={'name':'record_param_comms','cat':'cpu_op','ph':'X','ts':1.5,'dur':2.,'pid':8,'tid':9,
        'args':{'External id':31,'Seq':9,'Process Group Name':'0','Process Group Ranks':'[0, 1, 2, 3, 4, 5]',
            'Group size':6,'Rank':2,'In msg nelems':64,'Out msg nelems':384,'dtype':'BFloat16','Collective name':'_allgather_base'}}
    collected=original_reader.collect(iter([event]));require(collected['records'][0]['args']==event['args'],'Unchanged scalar identity counts/PG/sequence')
    fixture_dir=HERE/'sft31-current-loader-readiness-source-fixtures-resume-20261009-v1';fixture_dir.mkdir(exist_ok=False)
    trace=fixture_dir/'synthetic-clock.json';trace.write_text('{"schemaVersion":1,"baseTimeNanoseconds":123456789,"traceEvents":[],"traceName":"fixture","displayTimeUnit":"ms"}\n')
    require(reader.clock_metadata(trace)['actual_top_level_scalar_fields']=={'baseTimeNanoseconds':123456789,'displayTimeUnit':'ms','schemaVersion':1,'traceName':'fixture'},'Actual scalar clock header/trailer extraction')
    absent=fixture_dir/'synthetic-clock-absent.json';absent.write_text('{"traceEvents":[]}\n')
    require('baseTimeNanoseconds' in reader.clock_metadata(absent)['absent_fields'],'Missing clock base remains explicit')
    proof_path=HERE/'sft31-current-loader-readiness-source-proof-resume-20261009-v1.json'
    write(proof_path,{'status':'FULL_ROW_ONLY_INIT_AND_EXACT_REMAINING_TRACE_SOURCE_PROOF_PASS_RUNTIME_HELD',
        'full_initializer_inverse':True,'row_seam_only':'Original full INT4 group32 matrix decode/distribute becomes exact cropped-row decode/DTensor.from_local; all other initializer text restores exactly.',
        'frozen_FSDP_owner_unchanged':True,'native_owner_selector_added':False,
        'original_seed7_head_norm_buffer_state_source_preserved':True,
        'GPU_VA_policy':'No RLIMIT_AS mutation; retain inherited policy and record startup/final procVA envelope. RSS/Torch/NVML/deadline/output bounds retained separately.',
        'full_state_check':'Original/candidate all distinct parameters and all buffers compared by complete streamed raw local hashes plus global/local metadata and original head alias identity. No tensor payload saved. LoRA220/Bzero/FSDPmanaged410 gates. Checks after init timing.',
        'state_check_chunk_bytes':16*2**20,'fullmodel_owner_or_training_quality_promotion':False,
        'remaining_rank_delta':'Exactly three rank-only substitutions in original run body; full actual C0/source/archive/qualified trace contract, collect/scalar/stream bounds preserved.',
        'scalar_positive_fixture':True,'clock_header_trailer_positive_and_missing_fixture':True,
        'trace_clock_alignment_and_GPU_readiness_claim':False,'CPU':CPU()})
    old_plan_path=HERE/'sft31-layer-owner-checkpoint-probe-v1-plan.json';old_plan=read(old_plan_path)
    current_CPU=Q/'sft31_ignored_frozen_two_layer_CPU_readout_resume_20261009_v2'
    current_result=current_CPU/'worker/result.json';require(read(current_result)['device_state_and_owner_lifetime_qualified'],'Actual current local CUDA subset earned')
    sources=dict(old_plan['source_sha256'])
    paths=[worker_path,Path(__file__).resolve(),proof_path,HERE/'sft31_row_first_loader_facade_resume_20261009_v1.py',
        HERE/'sft31-row-first-decode-resume-20261009-result-v1.json',current_result,current_CPU/'receipt.json',current_CPU/'job.json',old_plan_path]
    paths+=list(local_import_closure([ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py',
        ROOT/'grpo_workstation_lab/adapters/qat_full_update.py',ROOT/'benchmarks/resum_training.py']))
    for path in paths:sources[str(path)]=sha(path)
    for path,digest in sources.items():require(sha(path)==digest,'Pinned inherited runtime source changed: '+path)
    stem=worker.STEM;prep_path=worker.PREP;mf_path=HERE/(stem+'manifest-v1.json')
    identity={**old_plan['checkpoint_identity'],'scope':'Full original factory initializer reads all original mapped parameter tensors; stat/header identity checked. No full23GB historical digest claimed.'}
    prep={'schema':'held_full_original_factory_row_only_initializer_pair_v1','default_off':True,'dispatch_allowed':False,
        'source_sha256':sources,'checkpoint_identity':identity,'modes':['control','candidate'],
        'decision':'Qualify complete original production-factory seed/head/buffer/local/global state for row-only loading and record startup diagnostic before any backward-owner or training experiment.',
        'resources':{'CPU':18,'math_threads_per_rank':3,'RSS_bytes':196*2**30,'GPU':list(range(6)),
            'GPU_AS_policy':'unchanged inherited, no hard VA cap','Torch_peak_bytes_per_GPU':20*2**30,
            'NVML_increment_MiB_per_GPU':22528,'mode_seconds':660,'controller_seconds':1380,'queue_seconds':1500,
            'retained_output_bytes':16*2**20,'state_hash_chunk_bytes':16*2**20},
        'cost_decision':{'limit':'One source-qualified two-group initialization/state pair; no forward/backward/optimizer/eval and no owner change.',
            'basis':'Original complete training children show max setup288–415s. Full-init pair allows660s/mode including streaming state checks after timing. It reads the original23.27GB checkpoint mappings, drops duplicate head hashing via alias identity, and streams full local state to CPU once per mode/card in16MiB chunks.',
            'why_cheaper_insufficient':'Eight CPU geometries and13 CUDA weights already prove decode/device behavior. They cannot establish original full410 mapping, production LoRA kaiming seed sequence, tied head/all buffers or actual startup.',
            'initialization_timing_limit':'Control then candidate single pair; page cache/thermal/repeatability not controlled. State gate is meaningful; startup result remains diagnostic and cannot promote a throughput best.'},
        'owner_optimization':False,'training_quality':'UNMEASURED','performance_promotion':False,
        'root_binding':'Only admission flags/source_sha256 may change; add root_source_admission link. Add heldprep+rootreview pins; MF adds admittedAPpin.'}
    write(prep_path,prep)
    mf={'label':'sft31_row_only_full_init_resume_20261009_v1','kind':'performance','gpus':list(range(6)),
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(worker_path),'--run','--plan',str(worker.AP),'--output','{output}'],
        'cpu_threads':18,'worker_threads':3,'max_ram_gib':196,'max_gpu_memory_mib':{str(i):22528 for i in range(6)},
        'timeout_seconds':1500,'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,
        'decision':prep['decision'],'hold_reason':'Root source/resource review and exclusive GPU0–5; no backward-owner or training promotion.',
        'source_sha256':{**sources,str(prep_path):sha(prep_path)}}
    write(mf_path,mf)
    loader_ready=HERE/(stem+'ready-v1.json');write(loader_ready,{'status':'HELD_FULL_ROW_ONLY_FACTORY_INITIALIZER_PAIR_READY',
        'preparation':link(prep_path),'manifest':link(mf_path),'worker':link(worker_path),'proof':link(proof_path),
        'source_count':len(sources),'source_archive_bytes':sum(Path(p).stat().st_size for p in sources),
        'resources':prep['resources'],'cost_decision':prep['cost_decision'],'root_binding':prep['root_binding']})
    # Bind only already earned rank scalar outputs/receipts; never read actual trace payload now.
    rows=[]
    for rank in range(1,6):
        version=5 if rank in (2,4) else 4
        scalar=HERE/f'sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-rank{rank}-result-v{version}.json'
        job=Q/f'sft31_native_CPU_layout_critical_profile_rank{rank}_readout_resume_20261009_v{version}'
        producer=HERE/f'sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-readout-admitted-plan-v{version}.json'
        earned=read(scalar);require(earned['rank']==rank and earned['status']=='QUALIFIED_SINGLE_RANK_COMPLETE_UPDATE_TRACE_ASSESSED','Earned rank scalar status')
        receipt=read(job/'receipt.json');require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'],'Earned rank actual C0')
        actual={'result':link(scalar),'job':link(job/'job.json'),'receipt':link(job/'receipt.json'),'producer_AP':link(producer)}
        paths=[reader_path,reader.ORIGINAL,Path(__file__).resolve(),proof_path,HERE/'e2b_pointer_profile_readout_v2_resume_20261008.py',
            HERE/f'sft31_host_layout_critical_profile_resume_20261008_readout_v{version}.py',
            ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/include/torch/csrc/distributed/c10d/ParamCommsUtils.hpp']
        rsources={str(p):sha(p) for p in paths}
        rsources.update({l['path']:l['sha256'] for l in actual.values()})
        rprep,rap,rout=reader.route(rank)
        rbody={'schema':'held_remaining_rank_original_collective_scalar_extraction_v1','default_off':True,'dispatch_allowed':False,
            'rank':rank,'reader':link(reader_path),'actual':actual,'source_sha256':rsources,
            'trace_identity_earned':{'SHA':earned['trace_SHA'],'maximum_bytes':512*2**20},
            'resources':{'CPU':1,'math_threads':1,'AS_bytes':256*2**20,'RSS_bytes':256*2**20,
                'worker_seconds':110,'outer_seconds':120,'output_bytes':2*2**20,'GPU':[]},
            'contract':'Same original complete-update retained trace. Exact External id/Seq/PG/rank/dtype/count and CPU ts/dur. Trace clock top-level scalars explicit, GPU readiness unknown. Reuse rank0 existing C0; no new raw rank0 trace read.'}
        write(rprep,rbody)
        prefix=reader.STEM+f'rank{rank}-';rmf_path=HERE/(prefix+'manifest-v1.json')
        rmf={'label':f'sft31_remaining_comm_args_rank{rank}_resume_20261009_v1','kind':'cpu','gpus':[],
            'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(reader_path),'--run','--rank',str(rank),'--plan',str(rap),'--output',str(rout)],
            'cpu_threads':1,'worker_threads':1,'max_ram_gib':.5,'timeout_seconds':120,
            'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,
            'decision':'Extract already-qualified collective entry/sequence/PG/count/clock scalars before attributing wait to fabric or changing GPU training.',
            'hold_reason':'Root review/admission; actual earned rank bindings already sealed. No GPU experiment.',
            'source_sha256':{**rsources,str(rprep):sha(rprep)}}
        write(rmf_path,rmf)
        # Resolve the actual rank-only reader namespace against the newly sealed held prep, without running readout.
        ns=reader.source_namespace(rank);require(ns['RANK']==rank and ns['PREP']==rprep and ns['RESULT']==scalar,'Actual rank-only namespace resolution')
        rows.append({'rank':rank,'preparation':link(rprep),'manifest':link(rmf_path),'AP':str(rap),'output':str(rout),
            'source_count':len(rsources),'resources':rbody['resources']})
    ready=HERE/'sft31-current-loader-readiness-ready-resume-20261009-v1.json'
    write(ready,{'status':'HELD_ROW_ONLY_FULL_INIT_AND_FIVE_EARNED_CPU_TRACE_JOBS_READY',
        'loader':link(loader_ready),'remaining_rank_jobs':rows,'proof':link(proof_path),
        'CPU_root_binding':'Copy each protected prep; change flags only, add root_source_admission={path,sha256}. AP sources=heldsources+heldprep pin+rootreview pin (actual bindings already pinned); MF=APsources+APpin. Root may use standard admit helper. Exact original run body independently rechecks actual job/source/receipt/qualified SHA/trace SHA.',
        'no_actual_trace_or_tensor_payload_reads_in_preparation':True,'CPU':CPU()})
    print(json.dumps({'ready':str(ready),'sha256':sha(ready),'loader_ready':str(loader_ready),'rank_jobs':len(rows),'CPU':CPU()}))


if __name__=='__main__':main()
