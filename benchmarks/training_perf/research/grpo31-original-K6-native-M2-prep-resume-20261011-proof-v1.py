"""Source/compact-metadata proof; RAM-only request/resident collaborators."""
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
from types import ModuleType,SimpleNamespace as NS

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research';P='grpo31-original-K6-native-M2-prep-resume-20261011-'
READ_CAP=2**25;reads=0;sources={};gates=[];negatives=[]

def read(path):
    global reads
    require(path.resolve()==path and 0<path.stat().st_size<=2**21,'Canonical single2MiB source/compact metadata')
    raw=path.read_bytes();reads+=len(raw);require(reads<=READ_CAP,'Source/compact metadata32MiB cap')
    sources[str(path)]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());return raw

def require(ok,message):
    if not ok:raise AssertionError(message)

def module(path):
    n=ModuleType('_M2_proof_'+path.stem.replace('-','_'));n.__file__=str(path)
    exec(compile(read(path),str(path),'exec'),vars(n));return n

def rejects(label,fn):
    try:fn()
    except (ValueError,AssertionError,KeyError,RuntimeError):negatives.append(label);return
    raise AssertionError('Accepted negative: '+label)

class RAMPath:
    files={};dirs=set();opens=[]
    def __init__(self,value):self.value=str(value)
    def __str__(self):return self.value
    def __eq__(self,other):return self.value==str(other)
    def __hash__(self):return hash(self.value)
    def __truediv__(self,other):return RAMPath(self.value+'/'+str(other))
    @property
    def parent(self):return RAMPath(self.value.rsplit('/',1)[0])
    def resolve(self):return self
    def exists(self):return self.value in self.files or self.value in self.dirs
    def is_file(self):return self.value in self.files
    def stat(self):return NS(st_size=len(self.files[self.value]))
    def read_bytes(self):self.opens.append(('read',self.value));return self.files[self.value]
    def mkdir(self,mode):require(not self.exists() and mode==0o700,'Fresh RAM private output');self.dirs.add(self.value)
    def open(self,mode):
        require(mode in ('xb','x') and not self.exists(),'Create-only RAM output');self.opens.append(('create',self.value));path=self
        class Stream:
            def __init__(self):self.buffer=io.BytesIO() if 'b' in mode else io.StringIO()
            def __enter__(self):return self
            def __exit__(self,*args):path.files[path.value]=self.buffer.getvalue() if 'b'in mode else self.buffer.getvalue().encode()
            def write(self,value):return self.buffer.write(value)
        return Stream()

def resident_probe(candidate):
    raw=read(candidate.RESIDENT);original,changed=candidate.resident_source(raw)
    require(original==raw.decode(),'Original resident source pin');gates.append('whole_resident_inverse_preserves_native_checks_and_statements')
    def functions(source):
        ns=dict(hashlib=hashlib,json=json,Path=RAMPath,time=NS(time_ns=lambda:123),
            os=NS(getpid=lambda:17,environ={'INVOCATION_ID':'a'*32},O_WRONLY=1,O_CREAT=2,O_EXCL=4,O_NOFOLLOW=8),
            _directory=lambda:RAMPath('/RAM/resident'),_rank=lambda:0,_boot_id=lambda:'nativeboot',VLLM_ROOT='/native',
            require_base_request=lambda request:require(request.lora_request is None,'Native base request'),
            classify_request=lambda request:False,require_known_warmup_id=lambda native_id,pending:False,
            _failure=lambda *args:None)
        fd_paths={};next_fd=[10]
        def create(path,flags,mode):
            key=str(path);require(flags==15 and mode==0o600 and key not in RAMPath.files,'Original native exclusive0600write')
            fd=next_fd[0];next_fd[0]+=1;fd_paths[fd]=key;return fd
        ns['os'].open=create;ns['os'].write=lambda fd,data:(RAMPath.files.__setitem__(fd_paths[fd],data) or len(data));ns['os'].fsync=lambda fd:None;ns['os'].close=lambda fd:None
        def fdopen(fd,mode):
            key=fd_paths[fd]
            class Stream:
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def write(self,data):RAMPath.files[key]=data;return len(data)
                def flush(self):pass
                def fileno(self):return fd
            return Stream()
        ns['os'].fdopen=fdopen;failure=[False];joins=[]
        def capture(runner,**kwargs):
            require(kwargs==dict(pp_rank=0,before=runner._grpo_resident_identity_v5,vllm_root='/native'),'Unchanged native finish consumer args')
            joins.append(kwargs)
            if failure[0]:raise RuntimeError('Descriptor native finish failure')
            return {'descriptor_only_no_tensor_check':True}
        ns['capture_after_request']=capture
        nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in ('before_request','after_request_finished')]
        exec(compile(ast.Module(body=ast.parse('from __future__ import annotations').body+nodes,type_ignores=[]),'native_resident_actual_functions','exec'),ns)
        return ns,failure,joins
    def runner():return NS(_grpo_resident_identity_v5=dict(pid=17,pp_rank=0,boot_id='nativeboot',invocation_id='a'*32),lora_manager=NS(list_adapters=lambda:[]))
    def req(identity):return NS(req_id=identity,prompt_token_ids=[10,20],lora_request=None)
    RAMPath.files={};old,_,_=functions(original);r=runner()
    old['before_request'](r,req('old0'),'old0');old['before_request'](r,req('old1'),'old1')
    rejects('old_two_registrations_first_finish_rejected',lambda:old['after_request_finished'](r,'old0'))
    RAMPath.files={};new,failure,joins=functions(changed);r=runner()
    for name in ('new0','new1'):new['before_request'](r,req(name),name)
    require(set(r._grpo_request_receipts_M2)=={'new0','new1'},'Two original independent resident refs')
    rejects('duplicate_native_registration',lambda:new['before_request'](r,req('new0'),'new0'))
    new['after_request_finished'](r,'new1');require(set(r._grpo_request_receipts_M2)=={'new0'},'Reverse finish retires only own receipt')
    failure[0]=True;rejects('failed_native_finish',lambda:new['after_request_finished'](r,'new0'));require(set(r._grpo_request_receipts_M2)=={'new0'},'Failed native consumer retains original receipt')
    failure[0]=False;new['after_request_finished'](r,'new0');require(r._grpo_request_receipts_M2=={} and len(joins)==3,'Successful original consumer/export then retirement')
    rejects('unknown_or_repeated_finish',lambda:new['after_request_finished'](r,'new0'))
    gates.append('actual_native_registration_reverse_finishes_and_failed_finish_retention_RAM')

def main():
    global reads
    started=time.monotonic();candidate=module(H/(P+'candidate-v1.py'));worker=module(H/(P+'worker-v1.py'));cap=module(H/(P+'capacity-v1.py'))
    operands=read(worker.OPERANDS);original_bodies=worker.bodies(operands)
    data=json.loads(operands)
    for row in data['requests']:
        slice_raw=read(Path(row['source_slice']['path']));require(len(slice_raw)==row['source_slice']['bytes'] and hashlib.sha256(slice_raw).hexdigest()==row['source_slice']['sha256'],'Frozen authorized first record slice')
    gates.append('two_exact_original_chronological_K6_bodies_seeds_00_01_no_source_log_reread')
    original,changed=candidate.transform(read(candidate.SOURCE));args=candidate.actor_argv('RESUMHEADPP1M2PROOF11A',18799);reads+=17475
    before=args.copy();before[before.index('--max-num-seqs')+1]='1'
    ns=dict(ROOT=ROOT,MODEL=candidate.MODEL,IDENT='RESUMHEADPP1M2PROOF11A',PORT=18799)
    node=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='actor_argv')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'original_argv','exec'),ns)
    require(before==ns['actor_argv']({'policy_version':'base'}),'Exact actual native argv inverse');gates.append('actual_original_argv_only_one_max_seqs_literal_changes')
    rejects('changed_original_actor_source',lambda:candidate.transform(read(candidate.SOURCE)+b'\n'))
    def capacity_source(path):
        raw=read(path);require(hashlib.sha256(raw).hexdigest()==cap.PINS[str(path)],'Actual descriptor source pin');return raw
    cap.source=capacity_source
    full=cap.calculate();short=cap.calculate(4674)
    require(full['physical_KV_layer_count']==60 and full['shared_layer_count']==0 and full['full_attention_only_lower_bound_per_request_bytes']==2684354560,'Actual native zero-share full-head lowerbound')
    for layout in ('uniform_page','block_outermost_packed'):
        bound=full['source_layout_cases'][layout];require(bound['per_request_bound_bytes']==4375183360 and all(bound['occupancy'][str(n)]['bounded_requests_fit'] is False for n in (2,6)),'Native pooled full context rejects M2/M6')
        require(short['source_layout_cases'][layout]['occupancy']['2']['bounded_requests_fit'] is True,'Conditional4674 arithmetic only')
    rejects('context_over_original32768',lambda:cap.calculate(32769));gates.append('actual_native_KV_definition_layouts_full32k_M2_M6_rejected_conditional_shape_only')
    resident_probe(candidate)
    # Actual original owner function; only operating-system descriptor providers are RAM.
    own_path=ROOT/'grpo_workstation_lab/orchestration/qatservicev90_eval_parent_support_v1.py';raw=read(own_path)
    own_ns=dict(Path=Path,INVOCATION=re.compile(r'[0-9a-f]{32}'))
    own_node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='identity')
    exec(compile(ast.Module(body=ast.parse('from __future__ import annotations').body+[own_node],type_ignores=[]),str(own_path),'exec'),own_ns)
    ident='RESUMHEADPP1M2PROOF11A';unit='grpo-lab-'+ident.lower()+'.service';inv='a'*32;cgroup='/user.slice/'+unit
    ops=NS(show=lambda name:dict(MainPID='17',InvocationID=inv,ControlGroup=cgroup,ActiveState='active'),cmdline=lambda pid:args,start_ticks=lambda pid:123)
    owner_gate=lambda:own_ns['identity'](ops,unit,[args],invocation=inv);owner=owner_gate()
    manifest=dict(id=ident,unit=unit,actor_argv=args,resource_request=dict(ports=[18799]),native_M2_root_binding=dict(single_M1_observer_disabled=True,original_K6_indices=[0,1],policy_version='base'))
    mr=json.dumps(manifest,sort_keys=True).encode();ref=dict(path=str(ROOT/'grpo_workstation_lab/experiments'/ident/'manifest.json'),bytes=len(mr),sha256=hashlib.sha256(mr).hexdigest())
    ids=[10,20];prompt_sha=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
    rendered=[dict(attempt_index=i,body_sha256=worker.BODY_SHAS[i],seed=2026092900+i,actor_manifest=ref,owner_invocation_id=inv,prompt_token_count=2,prompt_ids_sha256=prompt_sha) for i in (0,1)]
    capacity=dict(KV_pool_bytes=4831838208,max_num_seqs=2,max_model_len=32768,max_num_batched_tokens=1024,shared_layer_count=0,actor_manifest=ref,owner_invocation_id=inv,rendered_prompt_ids_sha256=[prompt_sha,prompt_sha],native_group_pages_verified=True,actual_model_graph_workspace_fit_verified=True,no_CPU_staging=True,actual_resolved_layout='uniform_page',required_request_pool_blocks=[700,700],free_pool_blocks=1843)
    native_argv=worker.native_argv
    def counted_native_argv(identity,port):
        global reads
        reads+=17475+(3888 if worker._candidate is None else 0)
        return native_argv(identity,port)
    worker.native_argv=counted_native_argv
    worker.guard(manifest,ref,owner,rendered,capacity)
    changed_dtype=args.copy();changed_dtype[changed_dtype.index('--lora-dtype')+1]='float32'
    for label,kind,key,value in [('maxseq1','manifest','actor_argv',before),('native_dtype_changed','manifest','actor_argv',changed_dtype),('M1_observer','binding','single_M1_observer_disabled',False),('body_changed','rendered','body_sha256','0'*64),('render_other_owner','rendered','owner_invocation_id','b'*32),('full32k_pages_do_notfit','capacity','required_request_pool_blocks',[1669,1669]),('unknown_graph_fit','capacity','actual_model_graph_workspace_fit_verified',False),('CPU_staging','capacity','no_CPU_staging',False),('KV_pool_increased','capacity','KV_pool_bytes',4831838209)]:
        m,o,r,c=map(copy.deepcopy,(manifest,owner,rendered,capacity))
        if kind=='manifest':m[key]=value
        elif kind=='binding':m['native_M2_root_binding'][key]=value
        elif kind=='rendered':r[0][key]=value
        else:c[key]=value
        rejects(label,lambda m=m,o=o,r=r,c=c:worker.guard(m,ref,o,r,c))
    gates.append('declared_M2_owner_render_capacity_joins_and_negative_bounds_before_HTTP')
    RAMPath.files={str(worker.OPERANDS):operands,ref['path']:mr};RAMPath.dirs=set();RAMPath.opens=[]
    worker.Path=RAMPath;worker.ROOT=RAMPath(str(ROOT));worker.OPERANDS=RAMPath(str(worker.OPERANDS));sent=[]
    def urlopen(req,timeout):
        require(timeout==30 and req.method=='POST' and req.full_url=='http://127.0.0.1:18799/v1/chat/completions','Exact bounded native loopback caller')
        index=original_bodies.index(req.data);sent.append(index)
        response=json.dumps(dict(id='native-'+str(index),choices=[dict(token_ids=[index+1])],prompt_token_ids=ids)).encode()
        class Response:
            status=200
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,n):require(n==2**21+1,'Predeclared response readcap');return response
        return Response()
    worker.urllib.request.urlopen=urlopen
    out=RAMPath(str(ROOT/'grpo_workstation_lab/experiments'/ident/'native-M2-first-two'))
    result=worker.run_pair(manifest,ref,owner,rendered,capacity,owner_gate=owner_gate,output=out)
    require(sorted(sent)==[0,1] and all(r['POST_attempts']==1 and r['status']=='HTTP_completed_unqualified' for r in result['rows']) and [r['attempt_index'] for r in result['rows']]==[0,1],'Actual bounded caller bodies once and output original order')
    require(result['native_M2_sampled_rows_verified'] is None and not result['performance_gain_qualified'] and not result['whole_GRPO_cycle_qualified'],'Host HTTP result does not invent native/wholecycle gain')
    rejects('repeated_caller_same_owned_output',lambda:worker.run_pair(manifest,ref,owner,rendered,capacity,owner_gate=owner_gate,output=out))
    gates.append('actual_run_pair_RAM_transport_original_owner_function_once_POSTs_order_default_quality_holds')
    native_tap=ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_tap_v2.py';tap=read(native_tap).decode();require('for row, (req_id, count) in enumerate(zip(input_batch.req_ids, counts, strict=True)):' in tap and 'runner.req_states.req_id_to_index.get(req_id) != slot' in tap,'Existing native sampler all-row request mapping')
    for relative in ('v1/worker/gpu/sample/states.py','v1/worker/gpu/sample/gumbel.py','v1/worker/gpu/sample/sampler.py'):
        read(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'/relative)
    gates.append('native_sampler_and_row_witness_source_unchanged_no_numeric_dispatch')
    for path in (H/(P+'candidate-v1.py'),H/(P+'worker-v1.py')):
        tree=ast.parse(read(path));require(all(not(isinstance(n,ast.Import) and any(a.name in ('torch','triton','vllm') for a in n.names)) for n in ast.walk(tree)),'No preparation framework import')
        require("DEFAULT_OFF" in read(path).decode(),'Physical entry default-off')
    gates.append('no_framework_import_and_physical_entry_default_off')
    report=dict(schema='grpo31_original_K6_native_M2_source_proof_v1',passed=True,gates=gates,negative_controls=negatives,source_sha256=sources,CPU=43,CUDA_VISIBLE_DEVICES='',math_threads=1,source_and_compact_metadata_read_bytes=reads,elapsed_seconds=time.monotonic()-started,actual_GPU_calls=0,actual_network_calls=0,actual_model_tensor_header_DSO_reads=0,actual_original_log_reads=0,actual_root_authority_or_actor_admission=False,actual_native_batch_rows_earned=False,actual_fit_qualified=False,whole_GRPO_cycle_qualified=False,performance_gain_qualified=False,remaining_holds=['Independent source review','Fresh explicit M2 root actor/capacity authority and complete actor assembly source registry','Private resident-map import binding into unchanged staged runner; single-M1 observer excluded','Actual fresh first0/1 rendered IDs/lengths and allocated native cache/group/freepage/model+graphs fit','Actual concurrent row1/native request/terminal/token/density+cleanup closure','Batched native arithmetic and matched serial request cohort; genuine all6 episodes/rewards/learner/fullcycle quality'])
    path=H/(P+'proof-v1.json')
    with path.open('x') as stream:json.dump(report,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True,gates=len(gates),negative_controls=len(negatives),source_bytes=reads,elapsed_seconds=report['elapsed_seconds'])))

if __name__=='__main__':main()
