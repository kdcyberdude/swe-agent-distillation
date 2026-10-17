"""Independent closed-artifact audit. Stdlib only; never runs GPU/model code."""
import argparse,ast,collections,csv,hashlib,json,math,struct
from pathlib import Path
EXPECTED=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/CPU_image_checks_v1/generated_full_e2b_v1/full_e2b_task_graph.json')
EXPECTED_SHA='20983f50de8a7810dc09198f44c35e45490a247cbdd51e087f515248538bf5ab'
MODEL_TYPES={120:18944,122:521,123:50,124:280,125:355,127:15,10:1}
WRAP=2**32
INVALID=2**63-2

def need(ok,message):
    if not ok:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def canonical_graph(graph):
    roots={}
    def root(name):
        if name not in roots:roots[name]=len(roots)
        return roots[name]
    tasks=[]
    for original in graph['all_tasks']:
        row=dict(original)
        for side in ('inputs','outputs'):
            if row[side] is not None:row[side]=[{**t,'base_ptr':root(t['base_ptr'])} for t in row[side]]
        tasks.append(row)
    return {'all_tasks':tasks,'all_events':graph['all_events'],'first_tasks':graph['first_tasks']}
def validate_graph(graph,full=False):
    tasks=graph['all_tasks'];events=graph['all_events'];counts=collections.Counter(t['task_type'] for t in tasks)
    need(tasks[0]['task_type']==0 and tasks[1]['task_type']==10,'terminate/BEGIN graph ABI changed')
    for t in tasks:
        for key in ('trigger_event','dependent_event'):
            need(t[key]==INVALID or 0<=t[key]<len(events),'invalid task dependency/event ID')
    for e in events:
        need(e['num_triggers']>0 and 0<=e['first_task_id']<=e['last_task_id']<=len(tasks),'invalid event task range/count')
    need(all(0<=t<len(tasks) for t in graph['first_tasks']),'invalid first task ID')
    if full:need(counts==collections.Counter({**MODEL_TYPES,0:1}) and len(events)==845,'not the expected complete35-layer task graph')
    return counts

def varint(data,index):
    value=shift=0
    while True:
        need(index<len(data) and shift<70,'truncated/invalid protobuf varint')
        b=data[index];index+=1;value|=(b&127)<<shift
        if b<128:return value,index
        shift+=7

def fields(data):
    index=0
    while index<len(data):
        tag,index=varint(data,index);wire=tag&7
        if wire==0:value,index=varint(data,index)
        elif wire==2:
            n,index=varint(data,index);value=data[index:index+n];index+=n
        elif wire in (1,5):
            n=8 if wire==1 else 4;value=data[index:index+n];index+=n
        else:raise ValueError('unsupported protobuf wire type')
        need(index<=len(data),'truncated protobuf field');yield tag>>3,value

def perfetto_events(path):
    """Narrow pinned tg4 Perfetto schema; no protobuf/runtime imports."""
    names={};pending={};result=[]
    for number,packet in fields(Path(path).read_bytes()):
        need(number==1 and isinstance(packet,bytes),'unexpected Perfetto Trace field')
        pkt=dict(fields(packet))
        if 12 in pkt:
            for field,value in fields(pkt[12]):
                if field==2:
                    event=dict(fields(value));names[event[1]]=event[2].decode()
        if 11 not in pkt:continue
        event=dict(fields(pkt[11]));kind=event.get(9);track=event.get(11);timestamp=pkt.get(8)
        need(kind in (1,2,3) and timestamp is not None and track is not None,'unexpected Perfetto event contract')
        if kind==1:
            name=event.get(23,b'').decode() if 23 in event else names.get(event.get(10))
            need(name is not None and track not in pending,'bad Perfetto BEGIN/name')
            pending[track]=(name,timestamp)
        elif kind==2:
            need(track in pending,'Perfetto END without BEGIN');name,begin=pending.pop(track);result.append((name,begin,timestamp))
        else:
            name=event.get(23,b'').decode();result.append((name,timestamp,timestamp))
    need(not pending,'dangling Perfetto BEGIN');return result

def audit_trace(stem,factory,task_counts,names):
    stem=Path(stem);meta=load(str(stem)+'.profiler.json');rawpath=Path(str(stem)+'.profiler.bin');data=rawpath.read_bytes()
    need(sha(rawpath)==meta['raw_sha256'],'raw profiler SHA mismatch')
    need(meta['dtype']=='uint64' and meta['byte_order']=='little' and meta['shape']==[meta['buffer_entries']] and len(data)==8*meta['buffer_entries'],'raw uint64 shape/size mismatch')
    for key in ('num_workers','num_local_schedulers','num_remote_schedulers','profiler_events_per_block'):
        need(meta[key]==factory[key],'trace geometry differs from actual admitted factory')
    w=factory['num_workers'];blocks=w+factory['num_local_schedulers']//4;capacity=2*factory['profiler_events_per_block']
    header=struct.unpack_from('<Q',data)[0];nblocks,groups=struct.unpack_from('<II',data)
    need(header==meta['header_word'] and nblocks==blocks and groups==meta['num_groups']==1 and blocks<=256,'worker/scheduler global header mismatch')
    need(meta['buffer_entries']==1+blocks*capacity,'profiler allocation capacity mismatch')
    elapsed=meta['launch_completed_monotonic_ns']-meta['launch_started_monotonic_ns']
    need(0<elapsed<WRAP and meta['timestamp_wrap_bound_passed'] and meta['wrap_bound_ns']==WRAP,'32-bit timestamp wrap bound unverified')
    need(str(stem)==meta['tracepath'],'raw trace stem provenance mismatch')
    rows=[];timestamps=[];per_block=[]
    for block in range(blocks):
        pending={};seen_zero=False;used=0;last_event=-1
        for slot in range(capacity):
            value=struct.unpack_from('<Q',data,8*(1+block+slot*blocks))[0]
            if not value:seen_zero=True;continue
            need(not seen_zero,'noncontiguous profiler writes/corrupt capacity tail');used+=1
            tag=value&0xffffffff;timestamp=value>>32;event_no=tag>>19;stream=(tag>>11)&255;kind=tag&3;typ=(tag>>2)&511
            need(stream==block and kind in (0,1,2) and typ in names,'raw block/type/phase tag mismatch')
            need((block<w if typ in MODEL_TYPES or typ==201 else block>=w),'worker/scheduler stream namespace collision')
            timestamps.append(timestamp)
            if kind==0:
                need(not pending and event_no==last_event+1,'event number gap/wrap or overlapping BEGIN');pending[typ]=(event_no,timestamp)
            elif kind==1:
                need(typ in pending,'END without BEGIN');begin_no,begin=pending.pop(typ)
                need(begin_no==event_no,'BEGIN/END event number mismatch');last_event=event_no
                rows.append((typ,names[typ],block,0,event_no,begin,timestamp,(timestamp-begin)&0xffffffff))
            else:
                need(event_no==last_event+1,'instant event counter gap');last_event=event_no
                rows.append((typ,names[typ],block,0,event_no,timestamp,timestamp,0))
        need(not pending and used<capacity,'dangling BEGIN or exhausted profiler capacity/overflow risk')
        per_block.append({'block':block,'entries_used':used,'entries_capacity':capacity})
    counts=collections.Counter(r[0] for r in rows if r[0] in MODEL_TYPES)
    need(counts==collections.Counter({t:n for t,n in task_counts.items() if t!=0}),'trace lacks/duplicates expected graph tasks; numerical subgraph is not full model')
    need(any(r[0]==204 and r[2]>=w for r in rows),'missing split scheduler prepare/END evidence')
    ordered=sorted(set(timestamps));need(bool(ordered),'empty profiler data')
    gaps=[b-a for a,b in zip(ordered,ordered[1:])]+[ordered[0]+WRAP-ordered[-1]];span=WRAP-max(gaps)
    need(span<=elapsed+1_000_000,'GPU timestamp span exceeds bounded host interval')
    csvpath=Path(str(stem)+'.csv')
    with csvpath.open() as f:
        exported=[(int(r['task_type_id']),r['task_type_name'],*[int(r[k]) for k in ('block_idx','group_idx','event_no','begin_ts','end_ts','duration_ns')]) for r in csv.DictReader(f)]
    need(collections.Counter(exported)==collections.Counter(rows),'CSV does not exactly represent raw profiler events')
    perfpath=Path(str(stem)+'.perfetto-trace');perf=perfetto_events(perfpath)
    need(collections.Counter(perf)==collections.Counter((r[1]+'_'+str(r[4]),r[5],r[6]) for r in rows),'Perfetto does not exactly represent raw task events')
    return {'passed':True,'task_counts':dict(counts),'row_count':len(rows),'header_blocks':blocks,'num_groups':groups,'host_upper_bound_ns':elapsed,'GPU_minimal_circular_span_ns':span,'capacity_per_block':per_block,'artifacts_sha256':{str(p):sha(p) for p in (rawpath,Path(str(stem)+'.profiler.json'),csvpath,perfpath)},'dependency_boundary':'graph dependencies audited structurally; profiler event_no is per-worker, not global task ID, so per-edge timing is not proved'}

def audit_numerics(report):
    expected={f'layer{layer}_{kind}' for layer in (0,15) for kind in ('norm','linear','gelu','chain_linear','chain_gelu','retained_linear')}|{f'rope{d}_{q}' for d in (256,512) for q in ('q','k')}
    rows={r['name']:r for r in report['records']}
    need(len(report['records'])==16 and set(rows)==expected,'partial/duplicate numerical operation coverage')
    need(report['limits']=={'relative_l2':.01,'max_error_over_reference_rms':.1},'frozen numerical limits changed')
    failed=[]
    for name,row in rows.items():
        m=row['candidate_FP64'];strict=name.endswith(('_norm','_gelu')) and '_chain_' not in name or name.startswith('rope')
        need(row['native_bit_exact_required']==strict,'native-bit requirement changed')
        passed=m['finite'] is True and all(math.isfinite(m[k]) and 0<=m[k]<=v for k,v in [('relative_l2',.01),('max_error_over_reference_rms',.1)]) and (not strict or row['native_BF16_mismatches']==0)
        if not passed:failed.append(name)
        need(row['passed']==passed,'operation passed flag disagrees with actual metrics')
    need(not failed and report['passed'] is True,'numerical/native-bit gate failed: '+','.join(failed))
    return {'passed':True,'operations':16,'native_BF16_mismatches':{n:r['native_BF16_mismatches'] for n,r in rows.items()},'full_model_numerical_bit_parity':False}

def closed_audit(input_dir,spec_path,spec_sha,receipt_path):
    # This is the only live-state gate: do not inspect worker files at all until
    # primary's queue has emitted its terminal receipt, even on timeout/failure.
    receipt=load(receipt_path);need(bool(receipt.get('finished_utc')),'job is not closed; worker artifacts were not read')
    need(sha(spec_path)==spec_sha,'closed candidate spec changed');spec=load(spec_path)
    need(receipt['label']==spec['queue_label'],'receipt is for another GPU job')
    result={'scope':'native vLLM prefill + resident persistent35-layer model step + HOST greedy sampling/token loop; not complete persistent autoregressive decoding or serving pipeline','full_quality_qualified':False,'performance_qualified':False,'receipt':receipt,'checks':{},'evidence_sha256':{str(spec_path):sha(spec_path),str(receipt_path):sha(receipt_path)}}
    def check(name,fn):
        try:result['checks'][name]={'passed':True,'detail':fn()}
        except Exception as error:result['checks'][name]={'passed':False,'error_type':type(error).__name__,'error':str(error)}
    root=Path(input_dir)
    check('terminal_success',lambda:need(receipt['exit_code']==0 and not receipt['timed_out'],'closed job failed/timed out; partial artifacts retained'))
    def read(path):
        path=Path(path);result['evidence_sha256'][str(path)]=sha(path);return load(path)
    expected=load(EXPECTED);need(sha(EXPECTED)==EXPECTED_SHA,'sealed expected graph changed');validate_graph(expected,True)
    result['evidence_sha256'][str(EXPECTED)]=EXPECTED_SHA
    factory_path=Path(spec['factory_spec_path']);numerical_path=Path(spec['numerical_factory_spec_path'])
    for p in (factory_path,numerical_path,Path(spec['reference_path'])):need(sha(p)==spec['source_sha256'][str(p)],'pinned source/spec/reference mismatch: '+str(p))
    factory=read(factory_path);numerical=read(numerical_path);reference=read(spec['reference_path'])
    for key in ('profiler_header_path','persistent_header_path','task_registry_header_path'):
        source=Path(factory[key]);need(sha(source)==factory['source_sha256'][str(source)],'admitted profiler/runtime/task source changed: '+str(source))
        result['evidence_sha256'][str(source)]=sha(source)
    profiler_path=next(Path(p) for p in factory['source_sha256'] if p.endswith('/mpk/profiler_persistent.py'))
    need(sha(profiler_path)==factory['source_sha256'][str(profiler_path)],'actual profiler decoder source changed')
    tree=ast.parse(profiler_path.read_text());names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='event_name_list' for t in n.targets)))
    result['evidence_sha256'][str(profiler_path)]=sha(profiler_path)
    def native():
        gate=read(root/'native_target_gate.json');need(gate['passed'] and gate['case85_tokens']==335,'native335 gate absent/failed')
        path=root/'native_controls.jsonl';result['evidence_sha256'][str(path)]=sha(path);controls=[json.loads(l) for l in path.read_text().splitlines()]
        need(len(controls)==9,'partial original native control prefix')
        targets=[r for r in controls if r['call']==4 and r['dataset']=='gsm8k' and r['index']==85];need(len(targets)==1,'missing native target')
        row=targets[0]
        for key in ('token_ids','text','finish_reason','stop_reason'):
            if key in reference:need(row[key]==reference[key],'fresh native335 differs: '+key)
        need(len(row['token_ids'])==335 and row['finish_reason']=='stop','wrong native natural stopping')
        return {'target_tokens':335,'all_nine_exact_reproduction_claimed':False,'target_stop_reason':row['stop_reason']}
    check('fresh_native335',native)
    check('per_operation_numerical',lambda:audit_numerics(read(Path(numerical['output_dir'])/'screen/report.json')))
    def full_graph():
        graph=read(Path(factory['output_dir'])/'task_graph_rank0.json');validate_graph(graph,True)
        need(canonical_graph(graph)==canonical_graph(expected),'full graph tasks/aliases/dependencies differ from sealed expected graph')
        return {'tasks':len(graph['all_tasks']),'events':len(graph['all_events']),'same_canonical_dependencies':True,'external_tensor_names_canonicalized_only':True}
    check('full35_layer_graph',full_graph)
    def trace(which):
        f=factory if which=='full_model' else numerical;base=Path(f['output_dir']);sidecars=list(base.rglob('*.profiler.json'))
        need(len(sidecars)==1,'missing/duplicate first '+which+' raw trace receipts')
        stem=str(sidecars[0])[:-len('.profiler.json')]
        graph_path=base/'task_graph_rank0.json' if which=='full_model' else base/'screen/compiled/task_graph_rank0.json'
        graph=read(graph_path);counts=validate_graph(graph,which=='full_model')
        need(sha(sidecars[0]) is not None,'missing trace sidecar')
        meta=read(sidecars[0]);need(meta['source_sha256']==f['source_sha256'],'trace source pins differ from factory')
        factory_source=next(p for p in f['source_sha256'] if p.endswith('/runtime_factory_v1/factory.py'))
        need(meta['factory_sha256']==f['source_sha256'][factory_source],'trace did not use admitted observer factory')
        return audit_trace(stem,f,counts,names)
    check('numerical_chain_trace',lambda:trace('numerical_chain'))
    check('full35_layer_first_step_trace',lambda:trace('full_model'))
    def generation():
        completed=read(root/'completion.json');candidate=read(root/'candidate/result.json');need(completed['completed'] and completed['candidate_tokens_exact'] and completed['candidate_tokens']==335,'full generation incomplete')
        need(candidate['token_ids']==reference['token_ids'] and candidate['finish_reason']=='stop','candidate natural tokens/finish mismatch')
        native_gate=read(root/'native_target_gate.json');need(candidate['stop_reason']==native_gate['fresh_stop_reason'],'candidate natural stop reason differs')
        need(not (root/'first_token_mismatch.json').exists() and not (root/'candidate/failure.json').exists() and not (root/'failure.json').exists(),'retained failure prohibits success')
        speed=read(root/'early_speed_screen.json');need(speed['passed'] and speed['matched_prefix_steps_without_trace_export']==8,'short conservative speed screen failed/missing')
        return {'natural_tokens_exact':335,'full_corpus_quality':False,'full_model_numerical_bit_gate':False,'speedup_claim':False}
    check('natural_generation',generation)
    result['short_model_milestone_passed']=all(r['passed'] for r in result['checks'].values())
    result['limitations']=['Only first model step is traced; later335-token trajectory is token/stop evidence, not per-step trace coverage.','CSV event numbers are per-worker; global task identity is absent, so graph dependency equality is structural evidence, not GPU per-edge execution proof.','Original native9 reproduction previously failed case79; a fresh case85 pass does not erase that failure.','No full persistent autoregressive loop, full serving integration, full functional corpus or matched600s speed claim.']
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path);p.add_argument('--spec',type=Path);p.add_argument('--spec-sha256');p.add_argument('--queue-receipt',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-cpu-only',action='store_true');a=p.parse_args()
    try:
        if a.expected_cpu_only:
            need(sha(EXPECTED)==EXPECTED_SHA,'sealed expected graph changed');graph=load(EXPECTED);counts=validate_graph(graph,True)
            report={'scope':'CPU expected graph/source only; no GPU trace read or claimed','expected_graph_sha256':EXPECTED_SHA,'tasks':len(graph['all_tasks']),'events':len(graph['all_events']),'task_counts':dict(counts),'GPU_evidence':False}
        else:
            need(all((a.input_dir,a.spec,a.spec_sha256,a.queue_receipt)),'closed worker directory/spec/SHA/terminal receipt required')
            report=closed_audit(a.input_dir,a.spec,a.spec_sha256,a.queue_receipt)
    except Exception as error:report={'short_model_milestone_passed':False,'error_type':type(error).__name__,'error':str(error),'GPU_execution':False}
    need(not a.output.exists(),'never overwrite an audit receipt');a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('checks','evidence_sha256')},indent=2))
    raise SystemExit(0 if report.get('short_model_milestone_passed',a.expected_cpu_only and 'error' not in report) else 1)
