"""Read-only generated DAG lifetime/dependency audit; standard library only."""
from pathlib import Path
import collections,hashlib,json
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
STAGE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3')
P=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/qualification_divergence/onepass_review_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    path=STAGE/'generated_full_e2b_fixed_view_v1/full_e2b_task_graph.json'
    assert sha(path)=='20983f50de8a7810dc09198f44c35e45490a247cbdd51e087f515248538bf5ab'
    graph=json.loads(path.read_text());tasks=graph['all_tasks'];events=graph['all_events']
    triggers=collections.defaultdict(list)
    for i,t in enumerate(tasks):
        if t['trigger_event']<len(events):triggers[t['trigger_event']].append(i)
    assert all(len(triggers[i])==e['num_triggers'] for i,e in enumerate(events) if i>0)
    # Event completion supplies all input producers as immediate predecessors.
    parents={i:tuple(triggers[t['dependent_event']]) for i,t in enumerate(tasks) if i>=2 and t['dependent_event']<len(events)}
    def ancestor(a,b):
        pending=list(parents.get(b,()));seen=set()
        while pending:
            i=pending.pop()
            if i==a:return True
            if i in seen:continue
            seen.add(i);pending.extend(parents.get(i,()))
        return False
    writers={};attentions=[]
    for i,t in enumerate(tasks):
        if t['task_type']==127:
            for out in t['outputs']:writers[out['base_ptr']]=i
        if t['task_type']==124:
            for inp in t['inputs']:
                if inp['base_ptr'].startswith('cache_'):attentions.append((i,inp['base_ptr']))
    assert len(writers)==30 and len(attentions)==35*8*2
    missing=[(i,name,writers.get(name)) for i,name in attentions if name not in writers or not ancestor(writers[name],i)]
    assert not missing
    roots=[i for i in range(2,len(tasks)) if i not in parents]
    assert roots==graph['first_tasks']
    end=[i for i,e in enumerate(events) if e['event_type']==910];assert len(end)==1
    leaves=triggers[end[0]]
    assert leaves==[len(tasks)-1]
    pending=[leaves[0]];reachable=set()
    while pending:
        i=pending.pop()
        if i in reachable:continue
        reachable.add(i);pending.extend(parents.get(i,()))
    assert set(range(2,len(tasks)))<=reachable
    source_paths=[path,STAGE/'generated_full_e2b_fixed_view_v1/full_e2b.cu',STAGE/'source/include/mirage/persistent_kernel/persistent_kernel.cuh',STAGE/'source/include/mirage/persistent_kernel/mpk_atoms.cuh',STAGE/'source/python/mirage/mpk/persistent_kernel.py',ROOT/'benchmarks/training_perf/mpk_staging/vllm_adapter/bridge.py',*[ROOT/'benchmarks/training_perf/mpk_staging/e2b/integration_v4'/n for n in ('native_export.py','onepass.py','driver.py','runtime_factory.py','cache_binding.py')],ROOT/'benchmarks/training_perf/mpk_staging/runtime_factory_v1/factory.py']
    result=dict(CPU_only=True,Torch_imports=0,task_count=len(tasks),event_count=len(events),KV_buffers=len(writers),KV_attention_reads=len(attentions),all_KV_store_ancestor_reads=True,all_tasks_reach_logits_completion=True,all_event_trigger_cardinalities_match=True,source_sha256={str(p):sha(p) for p in source_paths})
    (P/'graph_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
if __name__=='__main__':main()
