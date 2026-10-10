"""Bounded synthetic decoder/permit checks; never opens actual runtime or trace data."""
import argparse
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
READER=HERE/(PREFIX+'actual-reader-v2.py')
PREP=HERE/(PREFIX+'prepare-integration-v4.json')


def require(value,message):
    if not value:raise ValueError(message)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=HERE/(PREFIX+'actual-reader-proof-v2.json'));args=parser.parse_args()
    require(not args.output.exists(),'Append-only source proof')
    require(set(os.sched_getaffinity(0))=={43} and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU43 empty CVD/math1')
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30));resource.setrlimit(resource.RLIMIT_CPU,(110,110));start=time.monotonic()
    opened=[];source_bytes=0;fixture_read_opens=[]
    allowed={Path(__file__).resolve(),READER,PREP,HERE/(PREFIX+'worker-v1.py')}
    allowed.update(HERE/(PREFIX+name) for name in ('actual-reader-v1.py','actual-reader-proof-v1.json','independent-trace-reader-review-v1.json',
        'admitted-integration-v4.json','queue-manifest-integration-v4.json','root-actual-admission-v4.json','root-source-review-v4.json'))
    temp_root=None
    def audit(event,values):
        nonlocal source_bytes
        if event=='import':require(not str(values[0]).split('.')[0] in {'torch','numpy','triton','pynvml'},'No framework/GPU imports')
        if event=='open' and isinstance(values[0],(str,bytes,Path)):
            path=Path(os.fsdecode(values[0])).resolve()
            mode=values[1];reading=isinstance(mode,str) and ('r' in mode or '+' in mode)
            if not reading:return
            if temp_root is not None and path.is_relative_to(temp_root):fixture_read_opens.append(str(path))
            if str(path).startswith(str(HERE.parents[2])) or (temp_root is not None and path.is_relative_to(temp_root)):
                require(path in allowed or (temp_root is not None and path.is_relative_to(temp_root)),'Only owned source/tiny synthetic fixtures')
                require(path.stat().st_size<=16*2**20,'Source metadata perfile16MiB')
                source_bytes+=path.stat().st_size;require(source_bytes<=32*2**20,'Source/meta32MiB budget');opened.append(str(path))
    sys.addaudithook(audit)
    raw=READER.read_bytes();namespace=dict(__name__='bounded_combined_decoder',__file__=str(READER))
    exec(compile(raw,str(READER),'exec'),namespace)
    class Module:
        def __getattr__(self,key):return namespace[key]
        def __setattr__(self,key,value):namespace[key]=value
    reader=Module();reader_sha=hashlib.sha256(raw).hexdigest();prep_raw=PREP.read_bytes();prepared=json.loads(prep_raw)
    negatives=[]
    legacy=(HERE/(PREFIX+'actual-reader-v1.py')).read_bytes()
    require(reader.digest(legacy)=='7ed33406785ecb86ffaf7dec40f996fd2c28c223a4731d92bec5774f53707481','Frozen failed reader1 retained')
    import ast
    old_tree=ast.parse(legacy);new_tree=ast.parse(raw)
    unchanged=('require','digest','valid_sha','strict_json','partition','identifier','interval','contained','events','Scopes',
        'calibration','calls','family','decode','pinned_value','atomic_report')
    for name in unchanged:
        nodes=[next(node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name==name) for tree in (old_tree,new_tree)]
        require(ast.dump(nodes[0],include_attributes=False)==ast.dump(nodes[1],include_attributes=False),'Unchanged decoder/correlation body '+name)
    require(all(value['path']==reader.ADMITTED_PATHS[key] for key,value in reader.ADMITTED_REFS.items()),'Exact V4 source metadata paths only')
    proof1=json.loads((HERE/(PREFIX+'actual-reader-proof-v1.json')).read_bytes())
    held1=json.loads((HERE/(PREFIX+'independent-trace-reader-review-v1.json')).read_bytes())
    require(proof1['passed'] and not held1['passed'] and len(held1['blockers'])==3,'Passed synthetics and three failed source controls retained')
    def reject(name,callback):
        try:callback()
        except (ValueError,KeyError,OSError,TypeError,json.JSONDecodeError):negatives.append(name)
        else:raise AssertionError('Expected rejection: '+name)
    def x(name,cat,start,duration,rank=0,pid=77,tid=1,extra=None):
        args={} if extra is None else dict(extra)
        if cat in {'kernel','gpu_memcpy','gpu_memset','mystery_device'}:args['device']=rank
        return dict(name=name,cat=cat,ph='X',ts=start,dur=duration,pid=pid,tid=tid,args=args)
    registry=prepared['source_sha256'];source_path=str(HERE/(PREFIX+'worker-v4.py'))
    def fixture(rank):
        names=[f'combined/rank{rank}/Adam1/{name}/{i}' for i,name in enumerate(('native_frozen_forward','raw_P2P/_issue','default_FSDP/post_backward'))]
        device=dict(rank=rank,name='synthetic-card',UUID=prepared['GPU_UUIDs'][rank],total_memory_bytes=1,torch_version='descriptor',CUDA_build_version='descriptor')
        ledger=dict(schema='fresh_combined_profile_rank_v2',rank=rank,GPU_UUID=prepared['GPU_UUIDs'][rank],device=device,
            completed=True,methods_restored=True,failures=[],diagnostic_only=True,comparable_with_unprofiled=False,
            calls=[dict(label=name,source=dict(path=source_path,line=1,code_sha256='a'*64),properties=dict(phase='forward',stem='model.layers.0.mlp.gate_proj'),
                inputs=[dict(shape=[32,32],dtype='torch.bfloat16',device=f'cuda:{rank}')]) for name in names])
        rows=[x('SFT31/complete_update','user_annotation',0,100,pid=999),x('SFT31/complete_update','gpu_user_annotation',0,100),
            x(names[0],'gpu_user_annotation',10,30),x(names[1],'gpu_user_annotation',20,40),x(names[2],'gpu_user_annotation',50,20),
            x('native_marlin','kernel',10,20,rank),x('nccl_raw','kernel',20,40,rank),x('nccl_adapter','kernel',50,20,rank),
            x('copy','gpu_memcpy',75,10,rank),x('memset','gpu_memset',80,2,rank),x('nccl_unknown','kernel',86,4,rank),
            x('opaque','mystery_device',90,5,rank),x('metadata','metadata',0,1),x('zero','cuda_sync',50,0)]
        trace={'traceEvents':rows}
        calib={'traceEvents':[x('combined_sparse_calibration','user_annotation',0,10,pid=999),
            x('combined_sparse_calibration','gpu_user_annotation',2,7),x('calibration_matmul','kernel',3,5,rank)]}
        return trace,ledger,calib
    trace,ledger,calib=fixture(0);calibrated=reader.calibration(calib,0);value=reader.decode(trace,ledger,calibrated,0,registry)
    require(value['ROI_ns']==100000 and value['compute_union_ns']==20000 and value['transfer_union_ns']==64000
        and value['compute_transfer_overlap_ns']==10000 and value['device_busy_union_ns']==79000
        and value['device_idle_ns']==21000 and sum(value['disjoint_cells_ns'].values())==100000,'Disjoint overlap conservation')
    require(value['source_family_device_union_ns']['native_frozen_forward/forward/gate_proj']==20000
        and value['source_family_device_union_ns']['raw_P2P/_issue']==40000
        and value['source_family_device_union_ns']['default_FSDP/post_backward']==20000,'GPU unions, no CPU wrapper duration sums')
    nested=deepcopy(trace);nested['traceEvents'].append(x('SFT31/complete_update','gpu_user_annotation',0,100))
    reject('duplicate complete update annotation',lambda:reader.decode(nested,ledger,calibrated,0,registry))
    external=deepcopy(trace);external['traceEvents']=[e for e in external['traceEvents'] if e['name']!=ledger['calls'][0]['label']]
    external['traceEvents'] += [x(ledger['calls'][0]['label'],'user_annotation',5,35,pid=999,extra={'External id':8}),
        x('cudaLaunchKernel','cuda_runtime',9,1,pid=999,extra={'External id':8,'correlation':123})]
    next(e for e in external['traceEvents'] if e['name']=='native_marlin')['args']['correlation']=123
    actual=reader.decode(external,ledger,calibrated,0,registry)
    require(actual['source_family_device_union_ns']['native_frozen_forward/forward/gate_proj']==20000
        and actual['attribution_event_counts']['exact_GPU_launch_correlation']==1,'Exact kernel-launch correlation earns source only')
    conflicting=deepcopy(trace);conflicting['traceEvents'] += [x(ledger['calls'][1]['label'],'user_annotation',5,35,pid=999,extra={'External id':8}),
        x('cudaLaunchKernel','cuda_runtime',9,1,pid=999,extra={'External id':8,'correlation':123})]
    next(e for e in conflicting['traceEvents'] if e['name']=='native_marlin')['args']['correlation']=123
    require(reader.decode(conflicting,ledger,calibrated,0,registry)['unclassified_device_events']['kernel']==1,'Conflicting exact source evidence stays unclassified')
    other_stream=deepcopy(trace);next(e for e in other_stream['traceEvents'] if e['name']=='native_marlin')['tid']=2
    require(reader.decode(other_stream,ledger,calibrated,0,registry)['unclassified_device_events']['kernel']==1,'Cross-stream time containment cannot invent source causality')
    async_calib=deepcopy(calib);async_calib['traceEvents'][0].update(ts=0,dur=1)
    require(reader.calibration(async_calib,0)['passed'],'CPU calibration wrapper may finish before asynchronous CUDA work')
    replay=deepcopy(ledger);replay['calls'][0]['properties'].update(phase='backward',stem='model.layers.0.mlp.down_proj')
    require('native_frozen_forward/backward/down_proj' in reader.decode(trace,replay,calibrated,0,registry)['source_family_device_union_ns'],
        'Source-bound native replay phase and gate/up/down role')
    fractions={'traceEvents':[x('tiny','kernel',Decimal('0.0001'),Decimal('0.0001'))]}
    require(reader.events(fractions)[0][0][1]==(0,1),'Outward represented timestamp rounding below1ns peredge')
    for name,mutate in [('wrong device',lambda t:t['traceEvents'][5]['args'].update(device=1)),
        ('outside complete update',lambda t:t['traceEvents'][5].update(ts=101)),
        ('negative duration',lambda t:t['traceEvents'][5].update(dur=-1)),
        ('missing duration',lambda t:t['traceEvents'][5].pop('dur')),
        ('incomplete GPU event',lambda t:t['traceEvents'][5].update(ph='B')),
        ('missing complete GPU scope',lambda t:t['traceEvents'].pop(1))]:
        bad=deepcopy(trace);mutate(bad);reject(name,lambda b=bad:reader.decode(b,ledger,calibrated,0,registry))
    bad=deepcopy(ledger);bad['methods_restored']=False;reject('retained observer failure',lambda:reader.decode(trace,bad,calibrated,0,registry))
    bad=deepcopy(ledger);bad['calls'][0]['source']['path']='/unreviewed/source.py';reject('unreviewed source path',lambda:reader.decode(trace,bad,calibrated,0,registry))
    missing=deepcopy(calib);missing['traceEvents'].pop(1);reject('CPU calibration header does not earn GPU correlation',lambda:reader.calibration(missing,0))
    reject('duplicate JSON keys',lambda:reader.strict_json(b'{"traceEvents":[],"traceEvents":[]}'))
    reject('truncated JSON',lambda:reader.strict_json(b'{"traceEvents":['))
    reject('nonfinite JSON',lambda:reader.strict_json(b'{"value":NaN}'))
    reject('event count cap',lambda:reader.events({'traceEvents':[trace['traceEvents'][0]]*(reader.EVENT_CAP+1)}))
    with tempfile.TemporaryDirectory(prefix='combined-reader-synthetic-') as directory:
        temp_root=Path(directory).resolve();path=temp_root/'tiny.synthetic.json';path.write_bytes(b'{"traceEvents":[]}')
        reference=dict(path=str(path),bytes=path.stat().st_size,sha256=reader.digest(path.read_bytes()))
        bounded=reader.ReadBudget();bounded.read(reference,reader.TRACE_CAP,'raw_trace')
        require(bounded.reads[path]['completed'] and bounded.total==reference['bytes'],'Exactly once retained successful raw read')
        reject('second raw read',lambda:bounded.read(reference,reader.TRACE_CAP,'raw_trace'))
        oversized={**reference,'bytes':reader.TRACE_CAP+1};reject('64MiB pertrace cap before open',lambda:reader.ReadBudget().read(oversized,reader.TRACE_CAP,'raw_trace'))
        failed=reader.ReadBudget();reject('wrong SHA retained',lambda:failed.read({**reference,'sha256':'0'*64},reader.TRACE_CAP,'raw_trace'))
        require(failed.retained_failure is not None and not failed.reads[path]['completed'],'Retained failed read; no silent retry')
        reject('retry failed raw read',lambda:failed.read(reference,reader.TRACE_CAP,'raw_trace'))
        truncated=temp_root/'truncated.synthetic.json';truncated.write_bytes(b'{"traceEvents":[')
        ref=dict(path=str(truncated),bytes=truncated.stat().st_size,sha256=reader.digest(truncated.read_bytes()))
        failed=reader.ReadBudget();reject('truncated raw retained',lambda:failed.read(ref,reader.TRACE_CAP,'raw_trace'))
        require(failed.retained_failure['type']=='JSONDecodeError','Malformed retained receipt')
        link=temp_root/'link';link.symlink_to(path);reject('symlink before read',lambda:reader.ReadBudget().read({**reference,'path':str(link)},reader.TRACE_CAP))
        over=reader.ReadBudget();over.total=reader.TOTAL_CAP;reject('448MiB aggregate before read',lambda:over.read(reference,reader.TRACE_CAP,'raw_trace'))
        over=reader.ReadBudget();over.metadata=reader.METADATA_CAP;reject('32MiB metadata before read',lambda:over.read(reference,reader.TRACE_CAP))
        alias=temp_root/'parent-alias';alias.symlink_to(temp_root,target_is_directory=True)
        prior_opens=len(fixture_read_opens);prior_total=bounded.total
        reject('parent symlink alias cannot reread physical raw',lambda:bounded.read({**reference,'path':str(alias/path.name)},reader.TRACE_CAP,'raw_trace'))
        require(len(fixture_read_opens)==prior_opens and bounded.total==prior_total,'Parent alias rejection before any second open')
        hard=temp_root/'hard-alias.json';os.link(path,hard);prior_opens=len(fixture_read_opens)
        reject('hardlink cannot reread physical raw',lambda:bounded.read({**reference,'path':str(hard)},reader.TRACE_CAP,'raw_trace'))
        require(len(fixture_read_opens)==prior_opens and bounded.total==prior_total,'Device/inode dedup before hardlink second open')
        permit_path=temp_root/(PREFIX+'reader-root-permit-v2.json')
        with permit_path.open('wb') as stream:stream.truncate(reader.MIB+1)
        prior_opens=len(fixture_read_opens)
        reject('oversized root permit rejected before any read',lambda:reader.ReadBudget().read_permit(permit_path))
        require(len(fixture_read_opens)==prior_opens,'Permit cap checked by stat before opening')
        original_here,original_resource,original_signal,original_report=reader.HERE,reader.resource,reader.signal,reader.atomic_report
        original_argv=sys.argv;retained=[]
        reader.HERE=temp_root;reader.resource=NS(RLIMIT_AS=1,RLIMIT_CPU=2,setrlimit=lambda *a:None)
        reader.signal=NS(SIGALRM=1,signal=lambda *a:None,alarm=lambda *a:None);reader.atomic_report=lambda path,result:retained.append(result)
        sys.argv=[str(READER),'--read','--permit',str(permit_path),'--report',str(temp_root/'never-written.json')]
        try:reject('physical main oversized permit before any read',reader.main)
        finally:reader.HERE,reader.resource,reader.signal,reader.atomic_report=original_here,original_resource,original_signal,original_report;sys.argv=original_argv
        require(len(fixture_read_opens)==prior_opens and len(retained)==1 and not retained[0]['passed']
            and retained[0]['total_logical_bytes']==0,'Actual main retains failure with zero oversized permit reads')
        permit_path.write_bytes(b'{"tiny":true}')
        bootstrap=reader.ReadBudget();require(bootstrap.read_permit(permit_path)=={'tiny':True}
            and bootstrap.total==permit_path.stat().st_size and bootstrap.metadata==bootstrap.total,'Permit bytes counted in aggregate and metadata budgets')
    temp_root=None
    # Strict in-memory future receipts exercise only the declared schema, not actual root support.
    records={};count={}
    def ref(name,value):
        body=json.dumps(value,sort_keys=True,separators=(',',':')).encode();path=name if name.startswith('/') else '/synthetic/'+name
        record=dict(path=path,bytes=len(body),sha256=reader.digest(body));records[path]=(record,value,body);return record
    class Metadata:
        def __init__(self):self.total=0;self.metadata=0;self.reads={}
        def read(self,reference,cap,kind='metadata'):
            require(reference==records[reference['path']][0] and reference['bytes']<=cap,'Exact synthetic metadata pin/cap')
            body=records[reference['path']][2];require(reader.digest(body)==reference['sha256'] and len(body)==reference['bytes'],'Actual synthetic pinned bytes')
            count[reference['path']]=count.get(reference['path'],0)+1;require(count[reference['path']]==1,'One synthetic metadata/raw read')
            self.total+=len(body)
            if kind=='metadata':self.metadata+=len(body)
            require(self.total<=reader.TOTAL_CAP and self.metadata<=reader.METADATA_CAP,'Synthetic aggregate budget')
            self.reads[Path(reference['path'])]=dict(kind=kind,bytes=len(body),completed=True);return reader.strict_json(body)
    for record in reader.ADMITTED_REFS.values():
        body=Path(record['path']).read_bytes();require(reader.digest(body)==record['sha256'] and len(body)==record['bytes'],'Actual frozen CPU-only V4 source admission metadata')
        records[record['path']]=(record,reader.strict_json(body),body)
    plan=deepcopy(records[reader.ADMITTED_REFS['GPU_AP']['path']][1])
    prep_ref=dict(path=str(PREP),bytes=PREP.stat().st_size,sha256=reader.PREP_SHA);records[str(PREP)]=(prep_ref,prepared,prep_raw)
    ap,mf=reader.ADMITTED_REFS['GPU_AP'],reader.ADMITTED_REFS['GPU_MF']
    receipt=ref('C0',dict(exit_code=0,reason='completed',timed_out=False,resource_violation=False))
    archive=ref('archive',dict(schema='root_actual_training_source_archive_closure_v1',passed=True,current_and_archived_sources_closed=True,
        AP=ap,MF=mf,executed_training_source_sha256=reader.PROFILE_TENSOR_SHA))
    runtime=ref('runtime',dict(runtime_metadata_closure_passed=True,source_runtime_counts_and_cleanup_passed=True,
        combined_source_and_runtime_closure_passed=True,actual_productive_updates=6,GPU_AP=ap,GPU_MF=mf,actual_source_archive=archive,
        measured_loop=dict(profiling_diagnostic=True,comparable_with_unprofiled=False),actual_evidence={'C0':receipt}))
    job_output=reader.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prepared['job_label']
    rank_references=[];per_rank=[]
    for rank in range(6):
        rank_trace,rank_ledger,rank_calib=fixture(rank);base=f'{job_output}/worker/candidate/combined-route-profile/rank{rank}'
        trace_ref=ref(base+'/Adam1.trace.json',rank_trace)
        rank_ledger.update(trace_bytes=trace_ref['bytes'],trace_sha256=trace_ref['sha256'])
        rank_references.append(dict(rank=rank,trace=trace_ref,companion=ref(base+'/ledger.json',rank_ledger),
            calibration=ref(f'{job_output}/worker/candidate/rank{rank}.sparse-calibration.json',rank_calib)))
        original=plan['original_corpus']['batches'][0]['per_rank'][rank]
        per_rank.append(dict(device=rank_ledger['device'],original_batch=original,input_shape=[1,original['input_tokens']]))
    support=ref('support',dict(schema='combined_profile_original6_runtime_support_v1',passed=True,controller_sha256=reader.CONTROLLER_SHA,
        GPU_AP=ap,GPU_MF=mf,actual_source_runtime=runtime,profiled_rows_by_rank=[[False,True,False,False,False,False,False]]*6,
        all6_UUID_card_descriptor_inputshape_joined=True,all6_cleanup_and_actual_sparse_calibration_passed=True,metadata_stage=True,raw_trace_independent_hash=False,
        counts=dict(raw_gathers=827,async_gathers=413,training_protocol_joins=1654,private_VJPs=4900),per_rank=per_rank))
    review=ref('review',dict(source_review_passed=True,reviewed_source_sha256={str(READER):reader_sha}))
    cost=ref('cost',dict(root_authorized=True,CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=4*2**30,
        wall_hard_seconds=120,total_logical_bytes_cap=reader.TOTAL_CAP,exclusive_trace_reader=True))
    lease=ref('lease',dict(leases_released=True,GPU_UUIDs=plan['GPU_UUIDs'],actual_C0=receipt,job_label=prepared['job_label'],
        reader_cost=cost,boot_id='synthetic-boot',observed_monotonic_ns=0))
    permit=dict(schema='combined_profile_root_reader_permit_v2',root_authorized_after_C0=True,leases_released=True,job_label=prepared['job_label'],
        PREP=prep_ref,**reader.ADMITTED_REFS,actual_source_archive=archive,actual_source_runtime=runtime,diagnostic_runtime_support=support,
        actual_C0=receipt,reader_review=review,root_cost=cost,lease_release=lease,reader_sha256=reader_sha,ranks=rank_references,output=str(job_output))
    prior_path,prior_time=reader.Path,reader.time
    class BootPath:
        def read_text(self):return 'synthetic-boot'
    reader.Path=lambda value:BootPath() if str(value)=='/proc/sys/kernel/random/boot_id' else prior_path(value)
    reader.time=NS(monotonic_ns=lambda:0)
    count.clear();reader.permit_gates(permit,Metadata())
    bad_output=deepcopy(permit);bad_output['output']='/synthetic/job';count.clear()
    reject('unrelated absolute job output before metadata or raw reads',lambda:reader.run(bad_output,Metadata()))
    require(not count,'Canonical admitted job output before first artifact or metadata read')
    count.clear();joined=reader.run(permit,Metadata())
    require(len(joined['ranks'])==6 and all(row['ROI_ns']==100000 and row['CPU_wrapper_time_used_as_GPU_time'] is False for row in joined['ranks'])
        and len([name for name in count if name.endswith('Adam1.trace.json')])==6,'All6 exact device/card/inputshape joined synthetic decoding')
    def rebuild(values,root_permit):
        translated={};output={}
        def replace(value):
            if isinstance(value,dict):
                if set(value)=={'path','bytes','sha256'} and value['path'] in translated:return translated[value['path']]
                return {key:replace(item) for key,item in value.items()}
            if isinstance(value,list):return [replace(item) for item in value]
            return value
        for path,(old,value,body) in values.items():
            value=replace(value)
            if path==str(PREP):body=prep_raw
            elif path in {item['path'] for item in reader.ADMITTED_REFS.values()}:body=values[path][2]
            else:body=json.dumps(value,sort_keys=True,separators=(',',':')).encode()
            record=dict(path=path,bytes=len(body),sha256=reader.digest(body));translated[path]=record;output[path]=(record,value,body)
        return output,replace(root_permit)
    baseline_records,baseline_permit=deepcopy(records),deepcopy(permit)
    for name,key,field,new in [('runtime support absent','support','passed',False),('wrong async count','support','counts',{}),
        ('wrong profile rows','support','profiled_rows_by_rank',[[False]*7]*6),('source archive failure','archive','passed',False),
        ('runtime cleanup failure','runtime','source_runtime_counts_and_cleanup_passed',False),('failed C0','C0','exit_code',1),
        ('lease not released','lease','leases_released',False),('cost not exclusive','cost','exclusive_trace_reader',False),
        ('stale freelease receipt','lease','observed_monotonic_ns',-61*10**9),('wrong freelease boot','lease','boot_id','wrong'),
        ('instrumented timing mislabel','runtime','measured_loop',{'profiling_diagnostic':True,'comparable_with_unprofiled':True}),
        ('support claims raw trace independent hash','support','raw_trace_independent_hash',True),
        ('support not metadata only','support','metadata_stage',False)]:
        changed={path:deepcopy(item) for path,item in baseline_records.items()};changed['/synthetic/'+key][1][field]=new;records,permit=rebuild(changed,baseline_permit);count.clear()
        reject(name,lambda:reader.permit_gates(permit,Metadata()))
    for name,key,mutate in [('wrong rank inputshape','support',lambda value:value['per_rank'][0].update(input_shape=[1,99])),
        ('wrong rank card','support',lambda value:value['per_rank'][0]['device'].update(name='wrong')),
        ('wrong trace SHA in companion',str(job_output/'worker/candidate/combined-route-profile/rank0/ledger.json'),lambda value:value.update(trace_sha256='0'*64))]:
        changed={path:deepcopy(item) for path,item in baseline_records.items()};path=key if key.startswith('/') else '/synthetic/'+key;mutate(changed[path][1]);records,permit=rebuild(changed,baseline_permit);count.clear()
        reject(name,lambda:reader.run(permit,Metadata()))
        require(not any(name.endswith('Adam1.trace.json') for name in count),'Bad metadata rejected before any raw trace read')
    records,permit=baseline_records,baseline_permit
    reader.Path,reader.time=prior_path,prior_time
    # Exact interval tree agrees with independent brute force on nested/overlapping annotations.
    scopes=[(str(i),(i*100,10000-i*50)) for i in range(60)];index=reader.Scopes(scopes)
    for bounds in ((0,1),(500,800),(5999,6000),(9000,9500)):
        require(sorted(index.parents(bounds))==sorted(value for value in scopes if reader.contained(bounds,value[1])),'Contained scope tree inverse')
    require(not any(name.split('.')[0] in {'torch','numpy','triton','pynvml'} for name in sys.modules),'No installed framework import')
    output=dict(schema='combined_profile_decoder_source_proof_v2',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
        actual_trace_reads=0,actual_runtime_reads=0,actual_calibration_pass_claim=False,actual_GPU_correlation_earned=False,
        framework_imports=0,GPU_calls=0,model_or_finite_payload_reads=0,queue_calls=0,actual_V4_CPU_source_admission_bound=True,
        source_admission_fixture_is_synthetic=False,physical_reader_V4_admission_held=False,
        gates=dict(disjoint_compute_transfer_idle_overlap_conservation=True,actual_GPU_annotations_only=True,
            exact_GPU_launch_correlation_source_only=True,ambiguous_source_unclassified=True,all6_schema_and_explicit_permit_gates=True,
            malformed_truncated_and_retained_failure_controls=True,exactly_once_raw_read_and_aggregate_caps=True,
            contained_scope_tree_matches_bruteforce=True,source_only_bounded=True,permit_stat_cap_before_main_read=True,
            permit_bytes_in_phase_budget=True,canonical_job_output_before_reads=True,parent_alias_and_inode_dedup_before_open=True,
            unchanged_correlation_and_interval_source=True),negative_controls=negatives,
        synthetic_expected_partition={k:value for k,value in reader.decode(trace,ledger,calibrated,0,registry).items()
            if k in ('ROI_ns','compute_union_ns','transfer_union_ns','compute_transfer_overlap_ns','device_busy_union_ns','device_idle_ns','disjoint_cells_ns')},
        reviewed_source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in allowed},
        remaining_holds=['Independent decoder review','Actual sparse calibration of complete update GPU annotation/causal IDs on all6',
            'Implemented and independently reviewed earned combined_profile original-six runtime/source/descriptor closure; schema fixtures are synthetic only',
            'Actual successful profiler C0, released leases, exact AP/MF, root exclusive CPU cost/permit; no current real trace read'],
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4*2**30,
            wall_hard_seconds=120,wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=source_bytes,synthetic_fixture_only=True))
    args.output.write_text(json.dumps(output,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(passed=True,gates=len(output['gates']),negative_controls=len(negatives),resource=output['resource_receipt'])))


if __name__=='__main__':main()
