"""Closed historical ADK phase bounds from actual provider/event timestamps."""
import hashlib,json,pathlib,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text());ids=read(root/'benchmarks/task_ids.json')

def union(rows,start,end):
    merged=[]
    for a,b in sorted((max(start,a),min(end,b)) for a,b in rows if b>start and a<end):
        if b<=a:continue
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    return merged

def length(rows,start,end):return sum(b-a for a,b in union(rows,start,end))

assert union([(0,4),(2,6),(10,11)],1,10)==[(1,6)]
assert length([(0,2),(1,5)],0,10)==5 and length([(-2,20)],0,10)==10
assert length([(12,20)],0,10)==0 and length([],0,10)==0
reports={};sources=[root/'benchmarks/task_ids.json',pathlib.Path(__file__)]
for name,filename in [('E2B','readout_e2b_native_v2.json'),('31B_QAT','readout_31b_native_v1.json'),('Qwen_FP8','readout_qwen32_native_v1.json')]:
    path=d/filename;meta=read(path);run=pathlib.Path(meta['run']);window=read(run/'performance/window.json');start=window['start_clocks']['monotonic_ns']/1e9;offset=window['start_clocks']['realtime_ns']/1e9-start
    rows=[json.loads(l) for l in (run/'progress.jsonl').open()];intervals={k:[] for k in ('provider','tokenization_dispatch','before_first_provider','after_last_provider','between_provider','tool_handling')};previous=start;tasks=[];unmatched=[];tool_count=0;complete_provider_count=0;incomplete_provider_count=0;tools=[]
    sources.extend([path,run/'progress.jsonl',run/'performance/window.json'])
    for record in rows:
        instance=record['instance_id'];number=ids.index(instance)+1;assert record['task_number']==number
        folder=run/'episodes'/instance;end=start+record['benchmark_elapsed_seconds'];assert end>previous
        p=folder/'provider_calls.jsonl';calls=[]
        if p.exists():
            sources.append(p);logs=[json.loads(l) for l in p.open()];begins={r['call_id']:r for r in logs if r['type']=='start'};finishes={r['call_id']:r for r in logs if r['type'] in ('finish','error')}
            assert len(begins)==sum(r['type']=='start' for r in logs) and len(finishes)==sum(r['type'] in ('finish','error') for r in logs)
            for call,begin in begins.items():
                finish=finishes.get(call);client=begin['client_started_ns']/1e9;model=begin['model_started_ns']/1e9;done=finish['finished_ns']/1e9 if finish else end;assert previous-.05<=client<=model<=done<=end+.05
                assert not (finish or {}).get('streaming',False)
                calls.append(dict(call=call,client=client,model=model,end=done,closed=finish is not None))
                intervals['provider'].append((model,done));intervals['tokenization_dispatch'].append((client,model));complete_provider_count+=finish is not None;incomplete_provider_count+=finish is None
        calls.sort(key=lambda r:r['client'])
        for a,b in zip(calls,calls[1:]):
            assert a['end']<=b['client']+.001;intervals['between_provider'].append((a['end'],b['client']))
        if calls:
            intervals['before_first_provider'].append((previous,calls[0]['client']));intervals['after_last_provider'].append((calls[-1]['end'],end))
        else:intervals['before_first_provider'].append((previous,end))
        p=folder/'events.jsonl';function_calls={}
        if p.exists():
            sources.append(p)
            for event in [json.loads(l) for l in p.open()]:
                parts=(event.get('content') or {}).get('parts',[]);fc=[part['function_call'] for part in parts if 'function_call' in part];fr=[part['function_response'] for part in parts if 'function_response' in part]
                # Merged parallel responses carry the earliest timestamp. Do not
                # pretend that such a timestamp covers every tool's completion.
                if len(fc)>1 or len(fr)>1:
                    unmatched.append(dict(instance_id=instance,reason='parallel event timestamp cannot bound all tools'));continue
                if fc:function_calls[fc[0]['id']]=(event['timestamp']-offset,fc[0]['name'])
                if fr:
                    key=fr[0]['id'];tool_count+=1
                    if key not in function_calls:
                        unmatched.append(dict(instance_id=instance,reason='response without captured call'));continue
                    stamp,tool=function_calls[key];candidates=[r for r in calls if abs(r['client']-stamp)<.05 and r['closed']]
                    if len(candidates)!=1:
                        unmatched.append(dict(instance_id=instance,reason='nonunique model/event association',matches=len(candidates)));continue
                    call=candidates[0];done=event['timestamp']-offset
                    if done<call['end']-.001:
                        unmatched.append(dict(instance_id=instance,reason='tool response timestamp predates model completion'));continue
                    intervals['tool_handling'].append((call['end'],max(call['end'],done)))
                    tools.append(dict(task_number=number,instance_id=instance,name=tool,start=call['end'],end=max(call['end'],done)))
        tasks.append(dict(task_number=number,instance_id=instance,status=record['status'],start=previous,end=end,provider_calls=len(calls)));previous=end
    results={}
    for seconds in (600,1200):
        end=start+seconds;times={k:length(v,start,end) for k,v in intervals.items()};total=sum(times[k] for k in ('provider','tokenization_dispatch','before_first_provider','after_last_provider','between_provider'));assert abs(total-seconds)<.1,(name,total,seconds)
        # Tool handling is a measured subset of between-call/after-final time,
        # not an additional disjoint category. Subtract only its union.
        outside=seconds-times['provider']-times['tokenization_dispatch'];assert times['tool_handling']<=outside+.01
        whole=sum(max(0,min(end,b)-max(start,a)) for a,b in intervals['provider']);assert abs(whole-times['provider'])<.01
        count=peak=0
        for stamp,delta in sorted([(max(start,a),1) for a,b in intervals['provider'] if b>start and a<end]+[(min(end,b),-1) for a,b in intervals['provider'] if b>start and a<end]):count+=delta;peak=max(peak,count)
        assert peak==1
        results[str(seconds)]=dict(seconds=seconds,derived_first_window=seconds==600,phase_seconds=times,phase_percent={k:100*v/seconds for k,v in times.items()},outside_provider_and_tokenization_seconds=outside,outside_after_tool_handling_seconds=outside-times['tool_handling'],provider_max_concurrency=peak,completed_within_window=sum(t['status']=='complete' and t['end']<=end for t in tasks),tasks_started=sum(t['start']<end for t in tasks),ideal_upper_bound_from_removing_all_provider_time=seconds/(seconds-times['provider']))
    reports[name]=dict(run=str(run),windows=results,closed_provider_calls=complete_provider_count,unclosed_provider_calls=incomplete_provider_count,tool_responses=tool_count,tool_response_intervals=len(intervals['tool_handling']),unmatched_tool_events=unmatched,tasks=tasks,top_ten_tool_handling_intervals=sorted([dict(task_number=r['task_number'],instance_id=r['instance_id'],name=r['name'],seconds=r['end']-r['start']) for r in tools],key=lambda r:r['seconds'],reverse=True)[:10])
result=dict(completed=True,promoted=False,union_window_regressions=5,models=reports,source_sha256={str(p):sha(p) for p in sources},scope='Closed historical native same-image ADK runs only, exactfirst600s andfull1200s separately. Six-GPU allocation, original oldseed/compiled/prefix/partition settings unchanged; not new qualified32K evidence. Provider intervals include HTTP/API/model/postprocessing and exclude budget tokenization+dispatch. Beforefirst/afterlast include task setup/imports/grading/cleanup/retention and are bounds, not individually timed components. Between-provider gaps include tools and ADK orchestration. Tool handling is post-associated-model-finish to single-function response-event timestamp, including client/tool/postprocessing; never rawfunctioncall-to-response difference (call event timestamp predates inference). Tool subset may overlap other phase bounds and must not be added twice; parallel merged timestamps omitted. All17orother actual tasks use canonical one-based IDs. No fullpersistent megakernel or matched speed/quality/final600s promotion.')
(prep/'adk_phase_intervals_closed_v2.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:dict(first600_phase_percent=v['windows']['600']['phase_percent'],provider_max_concurrency=v['windows']['600']['provider_max_concurrency'],tool_response_intervals=v['tool_response_intervals'],unmatched=len(v['unmatched_tool_events']),top_three_tool_intervals=v['top_ten_tool_handling_intervals'][:3]) for k,v in reports.items()},indent=2))
