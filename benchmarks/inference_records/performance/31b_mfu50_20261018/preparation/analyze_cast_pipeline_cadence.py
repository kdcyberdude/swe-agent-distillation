"""Reuse the closed trace to separate compute intervals from pipeline waits."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean, median

from prepare_partition import HERE, save, sha


def union_ns(intervals):
    end = None
    total = 0
    for a, b in sorted(intervals):
        total += b - max(a, end if end is not None else a) if end is None or b > end else 0
        end = max(b, end if end is not None else b)
    return total


def analyze():
    proof = HERE/'cast_decode_profile_closed_audit_v1.json'
    audit = json.loads(proof.read_text())
    assert audit['current_policy_trace_qualified']
    database = Path(audit['trace_files'][0]['path'])
    assert sha(database) == audit['trace_files'][0]['sha256']
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True) as c:
        strings = dict(c.execute('SELECT id,value FROM StringIds'))
        contexts = defaultdict(list)
        for a, b, tid, text, si in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            text = text or strings.get(si, '')
            if text.startswith('execute_context'):
                contexts[tid].append((a, b, 1024 if text == 'execute_context_1(1024)_generation_0(0)' else 1))
                assert text in ('execute_context_1(1024)_generation_0(0)', 'execute_context_0(0)_generation_1(1)')
        contexts = {tid: sorted(rows) for tid, rows in contexts.items()}
        api = defaultdict(list)
        for a, b, tid, corr in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24, corr].append((a, b, tid))
        kernels = c.execute('SELECT deviceId,start,end,globalPid,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
    mapped, all_kernels, gpu_tids, heads = defaultdict(list), defaultdict(list), defaultdict(set), []
    for gpu, a, b, pid, corr, name in kernels:
        name = strings[name]
        category = 'NCCL' if 'nccl' in name.lower() else 'Marlin' if name.startswith('void marlin::Marlin<') else 'attention' if name == 'kernel_unified_attention' else 'head' if 'gemvx::kernel' in name else 'other'
        all_kernels[gpu].append((a, b, category))
        if category == 'head':
            assert gpu == 5
            heads.append((a, b))
        matches = [(tid, i) for ra, rb, tid in api[pid//2**24, corr]
                   for i, (na, nb, _) in enumerate(contexts.get(tid, [])) if na <= ra and rb <= nb]
        if len(matches) == 1:
            tid, i = matches[0]
            gpu_tids[gpu].add(tid)
            mapped[gpu, i].append((a, b, category))
    assert len(gpu_tids) == len(contexts) == 6
    assert all(len(tids) == 1 for tids in gpu_tids.values())
    ordered = {gpu: contexts[next(iter(tids))] for gpu, tids in gpu_tids.items()}
    geometry = [q for _, _, q in ordered[0]]
    assert Counter(geometry) == {1: 27, 1024: 5}
    assert all([q for _, _, q in rows] == geometry for rows in ordered.values())
    heads.sort()
    assert len(heads) == len(geometry) == 32
    begin, end = min(r[1] for r in kernels), max(r[2] for r in kernels)
    rows, devices = [], []
    for gpu in range(6):
        events = all_kernels[gpu]
        non_nccl = [(a, b) for a, b, cat in events if cat != 'NCCL']
        devices.append(dict(gpu=gpu, non_NCCL_kernel_union_ms=union_ns(non_nccl)/1e6,
            non_NCCL_fraction_of_capture=union_ns(non_nccl)/(end-begin),
            all_kernel_union_ms=union_ns([(a, b) for a, b, _ in events])/1e6))
        for i, (ca, cb, q) in enumerate(ordered[gpu]):
            events = mapped[gpu, i]
            compute = [(a, b) for a, b, cat in events if cat != 'NCCL']
            assert compute
            rows.append(dict(gpu=gpu, step=i, query_tokens=q, cpu_begin_ns=ca-begin,
                cpu_duration_ns=cb-ca, compute_begin_ns=min(a for a, b in compute)-begin,
                compute_end_ns=max(b for a, b in compute)-begin,
                non_NCCL_kernel_union_ns=union_ns(compute),
                context_kernel_begin_ns=min(a for a, b, _ in events)-begin,
                context_kernel_end_ns=max(b for a, b, _ in events)-begin))
    by_step = {(r['gpu'], r['step']): r for r in rows}
    prefills = [dict(step=i, stage0_compute_begin_ms=by_step[0, i]['compute_begin_ns']/1e6,
        last_stage_head_end_ms=(heads[i][1]-begin)/1e6,
        pipeline_span_ms=(heads[i][1]-begin-by_step[0, i]['compute_begin_ns'])/1e6)
        for i, q in enumerate(geometry) if q == 1024]
    adjacent_decode = [(heads[i][0]-heads[i-1][0])/1e6 for i in range(1, 32) if geometry[i] == geometry[i-1] == 1]
    report = dict(existing_trace_reused=True, new_GPU_jobs=0, GPU_profile_MTP_enabled=False,
        capture_ms=(end-begin)/1e6, geometry=geometry, prefill_queries=5120, decode_queries=27,
        head_calls=32, adjacent_decode_head_start_spacing_ms=dict(count=len(adjacent_decode),
            median=median(adjacent_decode), mean=mean(adjacent_decode), minimum=min(adjacent_decode), maximum=max(adjacent_decode)),
        devices=devices, prefill_pipeline_spans=prefills, context_steps=rows,
        mapping='Process+correlation ID API join; one containing launch-thread NVTX range. All six rank sequences agree. Head calls are ordered against the32 ordered last-stage contexts; each next context starts after the preceding head.',
        scope='Old nonMTP mixed5prefill/27decode capture, not the currentMTP4 workload or steady-state distribution. NonNCCL interval union measures observed kernels, not usefulFLOPs; excludedNCCL time may overlap kernels, waits or transfer. No idle-time or critical-path causality is inferred by subtraction. More native lanes is a testable pipeline-occupancy hypothesis, not a measured gain or proven hardware limit.',
        sustained_MFU_qualified=False, quality_qualified=False,
        source_sha256={str(p): sha(p) for p in (Path(__file__).resolve(), proof, database)})
    assert all(by_step[5, i+1]['context_kernel_begin_ns']+begin >= heads[i][1] for i in range(31))
    save(HERE/'cast_pipeline_cadence_CPU_v1.json', report)
    print(json.dumps({k: report[k] for k in ('capture_ms', 'geometry', 'adjacent_decode_head_start_spacing_ms', 'devices', 'prefill_pipeline_spans')}))


if __name__ == '__main__':
    analyze()
