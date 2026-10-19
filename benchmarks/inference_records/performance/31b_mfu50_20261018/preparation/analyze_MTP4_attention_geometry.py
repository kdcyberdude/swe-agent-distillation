"""Read closed trace launch geometry; infer no arithmetic or speedup result."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

from prepare_partition import HERE, save, sha


def analyze():
    audit_path = HERE/'MTP4_decode_profile_closed_audit_v1.json'
    phase_path = HERE/'MTP4_decode_profile_phase_analysis_v1.json'
    audit = json.loads(audit_path.read_text())
    assert audit['diagnostic_profile_capture_qualified']
    database = Path(audit['trace_files'][0]['path'])
    assert sha(database) == audit['trace_files'][0]['sha256']
    steps_path = database.parents[1]/'request_pipeline_steps.jsonl'
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True) as c:
        strings = dict(c.execute('SELECT id,value FROM StringIds'))
        ranges = defaultdict(list)
        for a,b,tid,text,si in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            text = text or strings.get(si, '')
            if text == 'gemma31b_assistant_propose': tag = 'assistant_propose'
            elif text == 'execute_context_0(0)_generation_1(5)': tag = 'target_forward'
            else: continue
            ranges[tid].append((a,b,tag))
        api = defaultdict(list)
        for a,b,tid,corr in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,corr].append((a,b,tid))
        kernels = c.execute('SELECT deviceId,start,end,globalPid,correlationId,demangledName,'
            'gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,staticSharedMemory,'
            'dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
        epoch,origin = c.execute('SELECT utcEpochNs,systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()
    begin,end = min(k[1] for k in kernels),max(k[2] for k in kernels)
    steps = [json.loads(line) for line in steps_path.read_text().splitlines()]
    capture_steps = [s for s in steps if origin+begin <= s['monotonic_ns'] <= origin+end]
    selected = defaultdict(list)
    for gpu,a,b,pid,corr,name,*geometry in kernels:
        name = strings[name]
        matches = {tag for ra,rb,tid in api[pid//2**24,corr]
            for na,nb,tag in ranges[tid] if na <= ra and rb <= nb}
        if not matches: continue
        tag = 'assistant_propose' if 'assistant_propose' in matches else 'target_forward'
        if 'attention' not in name.lower() and not (tag == 'assistant_propose' and 'gemvx' in name): continue
        selected[gpu,tag,name,tuple(geometry)].append((b-a)/1e6)
    geometry_rows = [dict(gpu=gpu,scope=tag,name=name,grid=list(geom[:3]),block=list(geom[3:6]),
        registers_per_thread=geom[6],static_shared_bytes=geom[7],dynamic_shared_bytes=geom[8],
        count=len(times),sum_ms=sum(times),mean_ms=sum(times)/len(times),
        mean_ms_per_16_scope_calls=sum(times)/16)
        for (gpu,tag,name,geom),times in selected.items()]
    geometry_rows.sort(key=lambda r:(r['gpu'],r['scope'],-r['sum_ms']))
    phases = json.loads(phase_path.read_text())
    costs = []
    for gpu in range(6):
        rows = phases['kernels_by_scope'][f'{gpu}:target_forward']
        groups = Counter()
        for row in rows:
            name = row['name']
            group = 'attention' if 'attention' in name.lower() else 'Marlin' if name.startswith('void marlin::') else 'other'
            groups[group] += row['sum_ms']/16
        costs.append(dict(gpu=gpu,kernel_sum_ms_per_target_pass=dict(groups)))
    report = dict(diagnostic_only=True,target_costs=costs,launch_geometry=geometry_rows,
        capture_host_monotonic_ns=[origin+begin,origin+end],session_epoch_ns=epoch,
        capture_steps=capture_steps,running_request_counts=dict(Counter(s['running'] for s in capture_steps)),
        query_count_totals=dict(Counter(s['total_tokens'] for s in capture_steps)),
        scope='Process/correlation-safe runtime and containing NVTX join. Kernel sums are not a whole-model critical path. Launch geometry alone does not prove which GEMV is the vocabulary head or which attention shape was used. Captured graph assistant head NVTX is unavailable. Host scheduler records are joined by the Nsight systemClockNs anchor, not UTC rounding. No useful-work MFU, speedup, full quality or attention accuracy claim.',
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),audit_path,phase_path,database,steps_path)})
    save(HERE/'MTP4_attention_geometry_CPU_v1.json',report)
    print(json.dumps(dict(target_costs=costs,running=report['running_request_counts'],
        scheduled=report['query_count_totals'],geometry=geometry_rows)))


if __name__ == '__main__':
    analyze()
