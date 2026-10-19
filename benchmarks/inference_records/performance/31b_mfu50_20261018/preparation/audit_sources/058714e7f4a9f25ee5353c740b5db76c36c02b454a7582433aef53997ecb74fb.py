"""Prove the local CTA resource exclusion; keep its performance cause unqualified."""
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

from prepare_partition import HERE,sha,save


def analyze():
    proof=HERE/'cast_decode_profile_closed_audit_v1.json';audit=json.loads(proof.read_text());assert audit['current_policy_trace_qualified']
    database=Path(audit['trace_files'][0]['path']);assert sha(database)==audit['trace_files'][0]['sha256']
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as c:
        limits=c.execute('SELECT id,name,smCount,maxShmemPerSm,maxRegistersPerSm FROM TARGET_INFO_GPU').fetchall()
        resources=c.execute('''SELECT k.deviceId,k.gridX,k.blockX,k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory,count(*),s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
            WHERE s.value LIKE '%ncclDevKernel_Broadcast%' OR s.value LIKE 'void marlin::Marlin<%'
            GROUP BY k.deviceId,k.gridX,k.blockX,k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory,s.value''').fetchall()
        nccl=c.execute("SELECT k.deviceId,k.start,k.end,k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id WHERE s.value LIKE '%nccl%'").fetchall()
        geometry=c.execute('''SELECT k.deviceId,s.value,k.gridX,k.gridY,k.blockX,k.dynamicSharedMemory,count(*),sum(k.end-k.start)/1e6
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId AND k.globalPid=(r.globalTid/16777216)*16777216
            JOIN NVTX_EVENTS n ON n.globalTid=r.globalTid AND n.start<=r.start AND r.end<=n.end
            LEFT JOIN StringIds ns ON n.textId=ns.id
            WHERE s.value LIKE 'void marlin::Marlin<%' AND coalesce(n.text,ns.value)='execute_context_1(1024)_generation_0(0)' AND k.deviceId IN(0,1,5)
            GROUP BY k.deviceId,s.value,k.gridX,k.gridY,k.blockX,k.dynamicSharedMemory''').fetchall()
    perdevice={}
    for gpu,name,sms,shared,registers in sorted(limits):
        rows=[r for r in resources if r[0]==gpu];broadcast=[r for r in rows if 'Broadcast' in r[-1]];marlin=[r for r in rows if r[-1].startswith('void marlin::Marlin<')]
        assert len(broadcast)==1 and marlin
        b=broadcast[0];assert b[1:6]==(1,128,96,36800,61760)
        assert all(r[1]==sms and r[4]+r[5]==101376 for r in marlin)
        assert 101376+b[4]+b[5]>shared
        events=[]
        for g,a,z,n in nccl:
            if g==gpu:events.extend(((a,n),(z,-n)))
        active=maximum=0
        for t,delta in sorted(events):active+=delta;maximum=max(maximum,active)
        perdevice[str(gpu)]=dict(name=name,physical_SM_count=sms,shared_bytes_per_SM=shared,registers_per_SM=registers,
            native_Marlin_grid_blocks=sms,Marlin_shared_bytes_per_CTA=101376,broadcast_shared_bytes_per_CTA=b[4]+b[5],
            combined_shared_bytes=101376+b[4]+b[5],cannot_share_one_SM=True,
            maximum_simultaneous_NCCL_grid_CTAs=maximum,
            raw_kernel_resources=[dict(grid=r[1],threads=r[2],registers_per_thread=r[3],static_shared=r[4],dynamic_shared=r[5],calls=r[6],name=r[7]) for r in rows])
    signatures=defaultdict(dict)
    for gpu,name,gx,gy,bx,sm,calls,ms in geometry:signatures[name,gx,gy,bx,sm][gpu]=dict(calls=calls,summed_ms=ms)
    assert len(signatures)==1;signature,values=next(iter(signatures.items()));assert set(values)=={0,1,5}
    assert all(r['calls']==240 for r in values.values())
    result=dict(local_CTA_shared_memory_exclusion_proven=True,causal_performance_effect_qualified=False,
        full_model_speedup_qualified=False,precision_or_launch_changed=False,per_GPU=perdevice,
        same_prefill_native_kernel_and_launch_geometry=dict(name=signature[0],grid=list(signature[1:3]),threads=signature[3],dynamic_shared_bytes=signature[4],per_GPU=values),
        observed_total_prefill_Marlin_duration_ratios_to_GPU5={str(g):values[g]['summed_ms']/values[5]['summed_ms'] for g in (0,1)},
        hypothesis='A persistent communication CTA makes at least one physical SM unavailable to the full-SM Marlin grid. Its delayed last CTA and inter-CTA reduction can extend a projection. The trace proves shared-memory exclusion and observes correlated duration/overlap; it does not prove this is the complete cause of the1.70..1.73x duration difference.',
        next_bounded_causal_test='Use the unchanged native Marlin operation, original captured31B represented inputs/weights and a separate real NCCL broadcast whose producer is deliberately delayed for a fixed100ms. Compare CUDA-event completion with/without the outstanding broadcast, including a control that waits for communication before the same operation. Keep producer token bytes exact, retain fixed-geometry repeats and all raw timing. This diagnoses scheduling without a new model arithmetic/backend. Require actual Nsight overlap and resource geometry. No model quality or useful32K/MFU credit is earned by repeated calibration rows.',
        possible_followup='Only if the causal control confirms the stall, evaluate deferring GPU polling or a private source-pinned Marlin grid-reservation prototype. Installed Python marlin_gemm exposes no SMS/grid argument; do not invent an environment knob, patch device properties or change global hardware/MPS settings. Any changed reduction schedule needs prospective operation accuracy and original model gates before promotion.',
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),proof,database,HERE/'cast_profile_phase_analysis_v1.json')})
    save(HERE/'cast_NCCL_Marlin_resource_conflict_v1.json',result)
    print(json.dumps(dict(resource_exclusion_proven=True,causal_performance_effect_qualified=False,
        shared_bytes=dict(Marlin=101376,NCCL_broadcast=98560,per_SM=102400),prefill_ratios=result['observed_total_prefill_Marlin_duration_ratios_to_GPU5'])))


if __name__=='__main__':analyze()
