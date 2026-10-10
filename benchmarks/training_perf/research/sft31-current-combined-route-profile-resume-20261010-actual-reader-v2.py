"""Default-off, bounded diagnostic trace decoder; no framework or finite payload reader."""
import argparse
import ast
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import stat
import time

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
ROOT=HERE.parents[2]
MIB=2**20
TRACE_CAP=64*MIB
COMPANION_CAP=4*MIB
CALIBRATION_CAP=256*1024
METADATA_CAP=32*MIB
TOTAL_CAP=448*MIB
REPORT_CAP=4*MIB
EVENT_CAP=400000
CALL_CAP=16384
PROVIDER_SHA='788ebbf343dbfd38cfdc6c60413b5323fedc2bff6059f1c2397b3a3f30e59179'
PREP_SHA='c598ff157c31960b1bbef5b1096ce37e35154b73f48f886c40d2ff9a4a1495fa'
PROFILE_TENSOR_SHA='b5093976aad1b5785def2bf88ad8947f72abb5682b4d953828150db1213f8ec1'
CONTROLLER_SHA='dd8f953601ea17fed4ed97be8126f2d41bf6e3e355aaeb5e99ec04b8838abe03'
ADMITTED_REFS={'GPU_AP': {'path': '/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-combined-route-profile-resume-20261010-admitted-integration-v4.json', 'bytes': 350877, 'sha256': '6751ce8db7d377e1a1271aec7a90c40b48fcf6165998c0820c16e3c9ed8e8620'}, 'GPU_MF': {'path': '/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-combined-route-profile-resume-20261010-queue-manifest-integration-v4.json', 'bytes': 138232, 'sha256': '197a6fac9bc02c8ce989b2cfdb8fa73c73367b00c5f02fe7e25eaf82307a5016'}, 'GPU_source_admission': {'path': '/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-combined-route-profile-resume-20261010-root-actual-admission-v4.json', 'bytes': 1716, 'sha256': '33c9caebfac3b1e7090e169fbd6c3e7ea324ca1eb4568d8d423b2b44452a80ed'}, 'source_review': {'path': '/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-combined-route-profile-resume-20261010-root-source-review-v4.json', 'bytes': 141612, 'sha256': '56fc2eee0bba8854c9b1b9b828a2b31c6c72032abcbc42eb1c8cc06b1ec8eeb9'}}
ADMITTED_PATHS={key:str(HERE/(PREFIX+name+'-v4.json')) for key,name in (
    ('GPU_AP','admitted-integration'),('GPU_MF','queue-manifest-integration'),
    ('GPU_source_admission','root-actual-admission'),('source_review','root-source-review'))}

GPU_CATS={'kernel','gpu_memcpy','gpu_memset','gpu_user_annotation'}
COMM={'raw_P2P','FSDP_adapter','comm_unknown','copy'}


def require(value,message):
    if not value:raise ValueError(message)


def digest(raw):return hashlib.sha256(raw).hexdigest()


def valid_sha(value):return isinstance(value,str) and len(value)==64 and all(x in '0123456789abcdef' for x in value)


def strict_json(raw):
    def pairs(values):
        result={}
        for key,value in values:
            require(key not in result,'Duplicate JSON key');result[key]=value
        return result
    def invalid(value):raise ValueError('Nonfinite JSON number: '+value)
    return json.loads(raw,parse_float=Decimal,parse_constant=invalid,object_pairs_hook=pairs)


def canonical_regular(path,cap):
    require(path.is_absolute() and path==path.resolve(strict=True)
        and not any(parent.is_symlink() for parent in path.parents),'Canonical file without parent symlink aliases')
    before=path.lstat()
    require(stat.S_ISREG(before.st_mode) and 0<before.st_size<=cap,'Regular bounded file before any read')
    return before


class ReadBudget:
    """One open per pinned file, before/after inode checks, retained failure receipts."""
    def __init__(self):self.total=0;self.metadata=0;self.reads={};self.identities=set();self.retained_failure=None
    def read(self,reference,cap,kind='metadata'):
        require(set(reference)=={'path','bytes','sha256'} and type(reference['bytes']) is int
            and 0<reference['bytes']<=cap and valid_sha(reference['sha256']),'Exact bounded pinned file reference')
        path=Path(reference['path']);before=canonical_regular(path,cap)
        require(before.st_size==reference['bytes'],'Regular exact pinned file before read')
        return self._read(path,before,reference,kind)
    def read_permit(self,path):
        return self._read(path,canonical_regular(path,MIB),None,'metadata')
    def _read(self,path,before,reference,kind):
        identity=(before.st_dev,before.st_ino)
        require(path not in self.reads and identity not in self.identities,'Exactly one raw/metadata read per physical file')
        require(self.total+before.st_size<=TOTAL_CAP and (kind!='metadata' or self.metadata+before.st_size<=METADATA_CAP),'Trace phase aggregate budget')
        self.identities.add(identity);self.reads[path]=dict(kind=kind,bytes=0,completed=False)
        try:
            with path.open('rb') as stream:
                actual=os.fstat(stream.fileno());require((actual.st_dev,actual.st_ino,actual.st_size,actual.st_mtime_ns)==
                    (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns),'Opened pinned identity')
                raw=stream.read(before.st_size+1);after=os.fstat(stream.fileno())
            self.total+=len(raw)
            if kind=='metadata':self.metadata+=len(raw)
            self.reads[path]['bytes']=len(raw)
            require(len(raw)==before.st_size and (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)==
                (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns),'Stable complete file read')
            if reference is not None:require(digest(raw)==reference['sha256'],'Pinned complete file SHA')
            result=strict_json(raw);self.reads[path]['completed']=True;return result
        except BaseException as error:
            self.retained_failure=dict(path=str(path),kind=kind,type=type(error).__name__,message=str(error));raise


_partition=None
def partition(roi,events):
    global _partition
    if _partition is None:
        provider=HERE/(PREFIX+'worker-v1.py');raw=provider.read_bytes()
        require(digest(raw)==PROVIDER_SHA,'Frozen disjoint interval accounting provider')
        tree=ast.parse(raw);node=next(value for value in tree.body if isinstance(value,ast.FunctionDef) and value.name=='device_partition')
        namespace={'require':require};exec(compile(ast.Module(body=[node],type_ignores=[]),str(provider),'exec'),namespace)
        _partition=namespace['device_partition']
    return _partition(roi,events)


def identifier(value):
    if type(value) is int:return str(value)
    if isinstance(value,str) and value.isdecimal():return str(int(value))
    return None


def interval(event):
    require(event.get('ph')=='X' and isinstance(event.get('args',{}),dict),'Complete interval with object args')
    values=[]
    for key in ('ts','dur'):
        value=event.get(key);require(type(value) is int or isinstance(value,Decimal),'Exact finite numeric microsecond timestamp')
        value=Decimal(value);require(value.is_finite() and value>=0,'Nonnegative finite trace timestamp');values.append(value)
    require(values[1]>=0,'Nonnegative complete interval')
    # Outward rounding covers all represented activity; each edge error is below 1 ns.
    return (int((values[0]*1000).to_integral_value(rounding=ROUND_FLOOR)),
        int(((values[0]+values[1])*1000).to_integral_value(rounding=ROUND_CEILING)))


def contained(inner,outer):return outer[0]<=inner[0] and inner[1]<=outer[1]


def events(trace):
    require(isinstance(trace,dict) and isinstance(trace.get('traceEvents'),list)
        and len(trace['traceEvents'])<=EVENT_CAP,'Complete bounded Chrome trace event list')
    output=[];ignored=defaultdict(int)
    for event in trace['traceEvents']:
        require(isinstance(event,dict) and isinstance(event.get('cat',''),str) and isinstance(event.get('name',''),str),'Well formed event')
        if event.get('ph')=='X':
            bounds=interval(event)
            if bounds[0]==bounds[1]:ignored['zero_duration_X']+=1
            else:output.append((event,bounds))
        else:
            require(event.get('cat') not in GPU_CATS,'Incomplete device event retained as failure')
            ignored[str(event.get('ph'))]+=1
    return output,dict(ignored)


class Scopes:
    """Contained annotations via maximum-stop tree; no quadratic trace/scope scan."""
    def __init__(self,rows):
        self.rows=sorted(rows,key=lambda value:value[1][0]);self.starts=[bounds[0] for _,bounds in self.rows]
        self.width=1
        while self.width<len(self.rows):self.width*=2
        self.maximum=[-1]*(2*self.width)
        for i,(_,bounds) in enumerate(self.rows):self.maximum[self.width+i]=bounds[1]
        for i in range(self.width-1,0,-1):self.maximum[i]=max(self.maximum[2*i],self.maximum[2*i+1])
    def parents(self,bounds):
        stop=bisect_right(self.starts,bounds[0])-1;result=[];pending=[(1,0,self.width-1)]
        while pending:
            node,left,right=pending.pop()
            if left>stop or self.maximum[node]<bounds[1]:continue
            if left==right:
                if left<len(self.rows):result.append(self.rows[left])
            else:
                middle=(left+right)//2;pending.extend(((2*node,left,middle),(2*node+1,middle+1,right)))
        return result


def calibration(trace,rank):
    require(type(rank) is int and rank in range(6),'One physical rank index')
    rows,_=events(trace)
    cpus=[bounds for event,bounds in rows if event.get('cat')=='user_annotation' and event['name']=='combined_sparse_calibration']
    kernels=[(event,bounds) for event,bounds in rows if event.get('cat')=='kernel'
        and type(event.get('args',{}).get('device')) is int and event['args']['device']==rank]
    require(len(cpus)==1 and kernels,'Actual sparse CPU annotation and rank CUDA kernel')
    pids={event.get('pid') for event,bounds in kernels};require(len(pids)==1,'One calibrated device lane PID')
    pid=next(iter(pids));require(type(pid) is int and pid>=0,'Actual calibrated CUDA device PID')
    annotations=[(event,bounds) for event,bounds in rows if event.get('cat')=='gpu_user_annotation'
        and event['name']=='combined_sparse_calibration' and event.get('pid')==pid]
    require(len(annotations)==1 and all(contained(bounds,annotations[0][1]) and event.get('tid')==annotations[0][0].get('tid') for event,bounds in kernels),
        'Actual same-lane GPU source annotation encloses fixture kernels')
    return dict(passed=True,device_pid=pid,clock='Captured GPU trace microseconds; CPU durations remain separate',
        complete_GPU_annotation_required=True,fixture_kernel_count=len(kernels))


def calls(ledger,rank,registry):
    require(type(rank) is int and rank in range(6),'One physical rank index')
    require(ledger.get('schema')=='fresh_combined_profile_rank_v2' and ledger['rank']==rank
        and ledger['completed'] is True and ledger['methods_restored'] is True and ledger['failures']==[]
        and ledger['diagnostic_only'] is True and ledger['comparable_with_unprofiled'] is False
        and isinstance(ledger['calls'],list) and len(ledger['calls'])<=CALL_CAP,'Successful restored diagnostic companion')
    result={}
    for ordinal,call in enumerate(ledger['calls']):
        label=call['label'];prefix=f'combined/rank{rank}/Adam1/'
        require(isinstance(label,str) and label.startswith(prefix) and label.endswith('/'+str(ordinal))
            and label not in result,'Exact unique source observer ordinal')
        source=call['source'];path=source['path'].split(':',1)[0]
        require(path in registry and type(source['line']) is int and source['line']>0
            and valid_sha(source['code_sha256']),'Actual owned source path/line/bytecode witness')
        require(isinstance(call['properties'],dict) and isinstance(call['inputs'],list),'Scalar properties and represented input metadata')
        for value in call['inputs']:
            require(isinstance(value['shape'],list) and all(type(x) is int and x>=0 for x in value['shape'])
                and isinstance(value['dtype'],str) and isinstance(value['device'],str),'Actual represented tensor shape/dtype/device')
        result[label]=call
    return result


def family(label,owned):
    if label in owned:
        name=label.rsplit('/',1)[0].split('/Adam1/',1)[1]
        if name in {'native_frozen_forward','original_BF16_weight_reconstruction','original_fixed_base_input_VJP'}:
            props=owned[label]['properties'];stem=props.get('stem','')
            role=next((role for role in ('gate_proj','up_proj','down_proj') if isinstance(stem,str) and stem.split('.')[-1]==role),'projection_unclassified')
            return name+'/'+str(props.get('phase','phase_unclassified'))+'/'+role
        return name
    if '/Adam1/centered_attention/' in label:return label.split('/Adam1/',1)[1].rsplit('/window',1)[0]
    return label


def decode(trace,ledger,calibrated,rank,registry):
    owned=calls(ledger,rank,registry);owned_names=set(owned);rows,ignored=events(trace);pid=calibrated['device_pid']
    def known(name):
        return name in owned or name in {'SFT31/complete_update','SFT/forward','SFT/backward','SFT/optimizer',
            'SFT31/gradient_validation_clip','SFT31/norm_all_reduce','SFT31/final_sync'} or name in {
            f'combined/rank{rank}/Adam1/centered_attention/{phase}/window{window}' for phase in ('forward','backward') for window in ('1024','None')}
    gpu_scopes=[(event,bounds) for event,bounds in rows if event.get('cat')=='gpu_user_annotation' and event.get('pid')==pid and known(event['name'])]
    require(len(gpu_scopes)<=2*CALL_CAP,'Bounded source GPU annotations')
    gpu_groups=defaultdict(list)
    for event,bounds in gpu_scopes:gpu_groups[event.get('tid')].append((event,bounds))
    gpu_indices={key:Scopes(values) for key,values in gpu_groups.items()}
    complete=[bounds for event,bounds in gpu_scopes if event['name']=='SFT31/complete_update']
    cpu_complete=[bounds for event,bounds in rows if event.get('cat')=='user_annotation' and event['name']=='SFT31/complete_update']
    require(len(complete)==len(cpu_complete)==1,'One actual complete optimizer-update CPU and GPU annotation')
    roi=complete[0];require(contained(roi,cpu_complete[0]),'Actual common-clock complete GPU scope within complete host scope')
    cpu_owned=[(event,bounds) for event,bounds in rows if event.get('cat')=='user_annotation' and known(event['name'])]
    require(len(cpu_owned)<=2*CALL_CAP,'Bounded CPU source annotations')
    cpu_groups=defaultdict(list)
    for event,bounds in cpu_owned:cpu_groups[(event.get('pid'),event.get('tid'))].append((event,bounds))
    cpu_indices={key:Scopes(values) for key,values in cpu_groups.items()}
    exact_external=defaultdict(set)
    for event,bounds in cpu_owned:
        external=identifier(event.get('args',{}).get('External id'))
        if external is not None:exact_external[external].add(event['name'])
    launches=defaultdict(set)
    for event,bounds in rows:
        if event.get('cat') not in {'cuda_runtime','cuda_driver'}:continue
        corr=identifier(event.get('args',{}).get('correlation'));external=identifier(event.get('args',{}).get('External id'))
        if corr is None:continue
        labels=set(exact_external.get(external,()))
        if not labels:
            index=cpu_indices.get((event.get('pid'),event.get('tid')));parents=[] if index is None else index.parents(bounds)
            if parents:
                width=min(stop-start for _,(start,stop) in parents)
                labels={parent['name'] for parent,(start,stop) in parents if stop-start==width}
        launches[corr].update(labels)
    intervals=[];classified=[];unknown=defaultdict(int);unsupported=defaultdict(int)
    for event,bounds in rows:
        cat=event.get('cat');args=event.get('args',{})
        if cat=='gpu_user_annotation':continue
        is_device=cat in {'kernel','gpu_memcpy','gpu_memset'} or ('device' in args and cat not in {'cuda_runtime','cuda_driver','external_correlation','cuda_sync','cuda_event'})
        if not is_device:
            if cat not in {'user_annotation','cuda_runtime','cuda_driver','external_correlation','cuda_sync','cuda_event','overhead',''}:unsupported[cat]+=1
            continue
        require(type(args.get('device')) is int and args['device']==rank and event.get('pid')==pid,'Exact calibrated rank device lane')
        require(contained(bounds,roi),'Every captured device interval belongs to complete Adam1 GPU scope')
        index=gpu_indices.get(event.get('tid'));parents=[] if index is None else index.parents(bounds)
        labels=set()
        if parents:
            width=min(stop-start for _,(start,stop) in parents)
            labels={scope['name'] for scope,(start,stop) in parents if stop-start==width}
        linked=launches.get(identifier(args.get('correlation')),set())
        if labels and linked and labels!=linked and labels<=owned_names and linked<=owned_names:labels=set();method='ambiguous_GPU_annotation_vs_exact_launch'
        elif linked and not labels<=owned_names:labels=set(linked);method='exact_GPU_launch_correlation'
        elif labels:method='actual_GPU_user_annotation'
        elif linked:labels=set(linked);method='exact_GPU_launch_correlation'
        else:method='unclassified_source'
        source=next(iter(labels)) if len(labels)==1 else 'unclassified_source'
        if len(labels)>1:method='ambiguous_source_labels';source='unclassified_source'
        name=event['name'].lower()
        if cat=='kernel':
            if 'nccl' in name:
                kind='raw_P2P' if '/raw_P2P/_issue/' in source else 'FSDP_adapter' if '/default_FSDP/' in source else 'comm_unknown'
            else:kind='device_unknown' if source in {'unclassified_source','SFT31/complete_update'} else 'compute'
        else:kind={'gpu_memcpy':'copy','gpu_memset':'memset'}.get(cat,'device_unknown')
        intervals.append(dict(start_ns=bounds[0],stop_ns=bounds[1],kind=kind))
        classified.append((source,kind,method,bounds))
        if source=='unclassified_source':unknown[cat]+=1
    require(intervals,'Actual device work in complete optimizer-update scope')
    result=partition(roi,intervals)
    # Family reports are unions of device intervals, never CPU durations or nested scope sums.
    by_family=defaultdict(list);methods=defaultdict(int)
    for label,kind,method,bounds in classified:
        by_family[family(label,owned)].append(dict(start_ns=bounds[0],stop_ns=bounds[1],kind=kind));methods[method]+=1
    require(len(by_family)<=CALL_CAP+16,'Bounded source family summary')
    sources={label:partition(roi,values)['device_busy_union_ns'] for label,values in sorted(by_family.items())}
    host_phases={event['name'] for event,_ in cpu_owned if event['name'] in {'SFT/forward','SFT/backward','SFT/optimizer'}}
    host_intervals=[dict(start_ns=bounds[0],stop_ns=bounds[1],kind='device_unknown') for event,bounds in cpu_owned
        if event['name']!='SFT31/complete_update']
    host_gap=partition(cpu_complete[0],host_intervals)['device_idle_ns'] if host_phases=={'SFT/forward','SFT/backward','SFT/optimizer'} else None
    result.update(rank=rank,GPU_UUID=ledger['GPU_UUID'],device=ledger['device'],device_ROI_ns=list(roi),
        host_complete_update_ns=cpu_complete[0][1]-cpu_complete[0][0],source_family_device_union_ns=sources,
        host_time_outside_captured_update_subscopes_ns=host_gap,host_gap_is_CPU_activity_or_device_idle_claim=False,
        attribution_event_counts=dict(methods),unclassified_device_events=dict(unknown),unsupported_nondevice_categories=dict(unsupported),
        ignored_noninterval_events=ignored,device_event_count=len(intervals),
        source_family_unions_may_overlap=True,CPU_wrapper_time_used_as_GPU_time=False,
        diagnostic_only=True,comparable_with_unprofiled=False)
    return result


def pinned_value(reference,reader,cap=16*MIB):return reader.read(reference,cap)


def permit_gates(permit,read):
    require(permit['schema']=='combined_profile_root_reader_permit_v2' and permit['root_authorized_after_C0'] is True
        and permit['leases_released'] is True and permit['job_label']=='sft31_current_combined_route_profile_original6_resume_20261010_v4',
        'Exact future root diagnostic permit after successful C0/released leases')
    prep=pinned_value(permit['PREP'],read);require(permit['PREP']['sha256']==PREP_SHA,'Exact frozen profile V4 PREP')
    require(ADMITTED_REFS is not None and all(permit[key]==value and value['path']==ADMITTED_PATHS[key]
        for key,value in ADMITTED_REFS.items()),'Exact frozen actual CPU V4 source admission pins; held until root outputs exist')
    plan=pinned_value(permit['GPU_AP'],read);mf=pinned_value(permit['GPU_MF'],read)
    admission=pinned_value(permit['GPU_source_admission'],read);root_review=pinned_value(permit['source_review'],read)
    require(admission['passed'] is True and admission['AP']==permit['GPU_AP'] and admission['MF']==permit['GPU_MF']
        and admission['PREP']==permit['PREP'] and admission['review']==permit['source_review']
        and admission['actual_productive_updates_required']==6 and admission['source_files']==len(plan['source_sha256'])
        and root_review['source_review_passed'] is True and root_review['all_qualification_held'] is True,'Actual prior CPU source admission; no GPU PASS implied')
    require(plan['job_label']==permit['job_label'] and plan['combined_profile']['root_admitted'] is True and plan['combined_profile']['source_review_passed'] is True
        and plan['combined_profile']['profiled_update']==1 and plan['combined_profile']['profiled_ranks']==list(range(6))
        and plan['original_corpus']==prep['original_corpus'] and plan['checkpoint_identity']==prep['checkpoint_identity']
        and plan['expected_profile_counts']==prep['expected_profile_counts'],'Actual admitted diagnostic plus protected input/checkpoint/counts')
    source=pinned_value(permit['actual_source_archive'],read)
    require(source['schema']=='root_actual_training_source_archive_closure_v1' and source['passed'] is True
        and source['current_and_archived_sources_closed'] is True and source['AP']==permit['GPU_AP']
        and source['MF']==permit['GPU_MF'] and source['executed_training_source_sha256']==PROFILE_TENSOR_SHA,
        'Pre-reviewed separate bounded current/archive source closure')
    runtime=pinned_value(permit['actual_source_runtime'],read)
    require(runtime['runtime_metadata_closure_passed'] is True and runtime['source_runtime_counts_and_cleanup_passed'] is True
        and runtime['combined_source_and_runtime_closure_passed'] is True and runtime['actual_productive_updates']==6
        and runtime['GPU_AP']==permit['GPU_AP'] and runtime['GPU_MF']==permit['GPU_MF']
        and runtime['actual_source_archive']==permit['actual_source_archive']
        and runtime['measured_loop']['profiling_diagnostic'] is True and runtime['measured_loop']['comparable_with_unprofiled'] is False,
        'Actual original-six diagnostic runtime support must be implemented/reviewed before trace reads')
    support=pinned_value(permit['diagnostic_runtime_support'],read)
    require(support['schema']=='combined_profile_original6_runtime_support_v1' and support['passed'] is True
        and support['controller_sha256']==CONTROLLER_SHA and support['GPU_AP']==permit['GPU_AP']
        and support['GPU_MF']==permit['GPU_MF'] and support['actual_source_runtime']==permit['actual_source_runtime']
        and support['profiled_rows_by_rank']==[[False,True,False,False,False,False,False]]*6
        and support['all6_UUID_card_descriptor_inputshape_joined'] is True
        and support['counts']==dict(raw_gathers=827,async_gathers=413,training_protocol_joins=1654,private_VJPs=4900)
        and support['all6_cleanup_and_actual_sparse_calibration_passed'] is True
        and support['metadata_stage'] is True and support['raw_trace_independent_hash'] is False,
        'Explicit future actual controller/descriptor/profiled-Adam1 support; no invented current PASS')
    receipt=pinned_value(permit['actual_C0'],read)
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt.get('timed_out')
        and not receipt.get('resource_violation') and permit['actual_C0'] in runtime['actual_evidence'].values(),'Actual successful C0 bound in runtime evidence')
    review=pinned_value(permit['reader_review'],read);cost=pinned_value(permit['root_cost'],read);lease=pinned_value(permit['lease_release'],read)
    require(review['source_review_passed'] is True and review['reviewed_source_sha256'][str(Path(__file__).resolve())]==permit['reader_sha256'],
        'Independent exact reader source review')
    require(cost['root_authorized'] is True and cost['CPU_affinity']==[43] and cost['CUDA_VISIBLE_DEVICES']==''
        and cost['RAM_hard_bytes']==4*2**30 and cost['wall_hard_seconds']<=120
        and cost['total_logical_bytes_cap']==TOTAL_CAP and cost['exclusive_trace_reader'] is True,
        'Root reviewed exclusive bounded CPU trace-read cost')
    require(lease['leases_released'] is True and lease['GPU_UUIDs']==plan['GPU_UUIDs']
        and lease['actual_C0']==permit['actual_C0'] and lease['job_label']==permit['job_label']
        and lease['reader_cost']==permit['root_cost'] and lease['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and 0<=time.monotonic_ns()-lease['observed_monotonic_ns']<=60*10**9,
        'Evidence-bound all-six released lease receipt')
    require(mf['source_sha256']=={**plan['source_sha256'],permit['GPU_AP']['path']:permit['GPU_AP']['sha256']},'Actual exact AP/MF source registry')
    require(len(permit['ranks'])==6 and all(type(value['rank']) is int for value in permit['ranks'])
        and [value['rank'] for value in permit['ranks']]==list(range(6)),'Exactly all six rank traces')
    return plan,support


def atomic_report(path,result):
    raw=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n';require(len(raw.encode())<=REPORT_CAP,'Bounded tiny decoder report')
    with path.open('x') as stream:stream.write(raw)


def run(permit,reader):
    output=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/permit['job_label']
    require(permit['job_label']=='sft31_current_combined_route_profile_original6_resume_20261010_v4'
        and permit['output']==str(output),'Exact canonical admitted original-six job output before artifact reads')
    plan,support=permit_gates(permit,reader)
    result=[]
    for item in permit['ranks']:
        rank=item['rank'];expected=output/'worker'/'candidate'
        require(item['trace']['path']==str(expected/'combined-route-profile'/f'rank{rank}'/'Adam1.trace.json')
            and item['companion']['path']==str(expected/'combined-route-profile'/f'rank{rank}'/'ledger.json')
            and item['calibration']['path']==str(expected/f'rank{rank}.sparse-calibration.json'),'Exact original six profiler artifact paths')
        ledger=reader.read(item['companion'],COMPANION_CAP,'companion')
        require(ledger['GPU_UUID']==plan['GPU_UUIDs'][rank] and ledger['device']==support['per_rank'][rank]['device']
            and support['per_rank'][rank]['original_batch']==plan['original_corpus']['batches'][0]['per_rank'][rank]
            and support['per_rank'][rank]['input_shape']==[1,plan['original_corpus']['batches'][0]['per_rank'][rank]['input_tokens']],
            'Actual descriptor UUID/card and exact original rank input metadata')
        require(ledger['trace_bytes']==item['trace']['bytes'] and ledger['trace_sha256']==item['trace']['sha256'],'Companion binds complete trace bytes/SHA')
        calib=calibration(reader.read(item['calibration'],CALIBRATION_CAP,'calibration'),rank)
        trace=reader.read(item['trace'],TRACE_CAP,'raw_trace')
        value=decode(trace,ledger,calib,rank,plan['source_sha256']);value.update(original_batch=support['per_rank'][rank]['original_batch'],
            original_input_shape=support['per_rank'][rank]['input_shape']);result.append(value);del trace
    return dict(schema='combined_profile_disjoint_decoder_report_v1',passed=True,diagnostic_only=True,
        comparable_with_unprofiled=False,quality_promotion=False,profile_route='ReadyV4 forward-only P2P plus fused centered attention',
        actual_source_runtime=permit['actual_source_runtime'],actual_source_archive=permit['actual_source_archive'],
        GPU_AP=permit['GPU_AP'],GPU_MF=permit['GPU_MF'],ranks=result,
        critical_rank_by_device_ROI=max(result,key=lambda value:value['ROI_ns'])['rank'],
        critical_rank_by_host_complete_update=max(result,key=lambda value:value['host_complete_update_ns'])['rank'],
        read_receipt=dict(total_logical_bytes=reader.total,metadata_logical_bytes=reader.metadata,
            files={str(path):value for path,value in reader.reads.items()},exactly_once_raw_trace_reads=True),
        qualification='Instrumentation changes timing; no comparable MFU/gain/training-quality claim')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true');parser.add_argument('--permit',type=Path);parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if not args.read:
        print(json.dumps(dict(default_off=True,dispatch_allowed=False,actual_trace_reads=0,
            held='Future diagnostic runtime support/root permit/independent review/cost are required')));return
    require(args.permit==HERE/(PREFIX+'reader-root-permit-v2.json') and args.report is not None
        and not args.report.exists() and not args.report.with_suffix('.failure.json').exists(),'One exact future root permit and append-only output')
    require(set(os.sched_getaffinity(0))=={43} and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
        and all(os.environ.get(key)=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Exclusive CPU43/empty CVD/math1')
    budget=ReadBudget()
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    def deadline(*args):raise TimeoutError('Bounded120s trace reader')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(120)
    try:
        permit=budget.read_permit(args.permit)
        require(digest(Path(__file__).read_bytes())==permit['reader_sha256'],'Actual own reviewed reader SHA')
        atomic_report(args.report,run(permit,budget))
    except BaseException as error:
        atomic_report(args.report.with_suffix('.failure.json'),dict(schema='combined_profile_reader_retained_failure_v1',passed=False,
            type=type(error).__name__,message=str(error),retained_failure=budget.retained_failure,
            read_receipt={str(path):value for path,value in budget.reads.items()},total_logical_bytes=budget.total,
            retry_same_trace_set_allowed=False,quality_promotion=False));raise
    finally:signal.alarm(0)


if __name__=='__main__':main()
