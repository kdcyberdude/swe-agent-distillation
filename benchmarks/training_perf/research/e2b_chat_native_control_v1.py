"""ONE nativeV3 scorer replay; reuse captured FP32 candidate without rerunning it."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

from e2b_actor_density_v1 import ROOT,UUIDS,require,sha,write,comparisons,inherited_leases


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    packet=json.loads(args.packet.read_text());inherited_leases((2,))
    require(os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and len(os.sched_getaffinity(0))==4,'Only nativeGPU2/four queue cores required')
    for path,digest in packet['source_sha256'].items():require(sha(path)==digest,'Pinned evidence/source changed: '+path)
    args.output.mkdir(exist_ok=True);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('80s native control deadline')))
    signal.setitimer(signal.ITIMER_REAL,80)
    import torch
    import e2b_grpo_native_v3 as native
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(21*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=lambda:[getattr(owner,key) for owner,key in native.PRECISION_FLAGS]
    require(flags()==packet['original_body_flags']==[False,True,True,True],'Original shared body flags required')
    require(list(torch.cuda.get_device_capability(0))==packet['retained_candidate_SM']==[8,9],'Same actual SM89 learner required')
    checkpoint=Path(packet['checkpoint_identity']['path']);stat=checkpoint.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==packet['checkpoint_identity']['stat'],'Same frozen full checkpoint required')
    policy=native.make_policy(device='cuda:0');policy.eval();loaded=time.monotonic()
    require(len(policy.adapter_target_names)==50 and all(bool((p==0).all()) for n,p in policy.named_parameters()
        if n.endswith('lora_B.weight')),'Same zeroB seeded native policy required')
    segment=native.objective.Segment.from_dict(packet['segment'])
    require(len(segment.input_ids)==542 and segment.action_count==450,'Only retained92+450 natural chat IDs')
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    require(gemma.eager_attention_forward.__name__=='eager_attention_forward','Original native attention only')
    record={'schema':'e2b_actual_chat_native_control_v1','physical_gpu':2,'UUID':UUIDS[2],
        'SM':list(torch.cuda.get_device_capability(0)),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'packet_sha256':sha(args.packet),'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
        'original_body_flags':flags(),'source_candidate_request_id':packet['request_id'],
        'FP32_candidate_replayed':False,'actor_restarted':False,'new_generation':False,'optimizer_steps':0}
    try:
        with torch.no_grad():control=native.score_selected_actions(policy,segment).cpu().tolist()
        record['control_scores']=control;record['control_vs_actor']=comparisons(packet['actor_scores'],control)
        record['retained_FP32_candidate_vs_actor']=comparisons(packet['actor_scores'],packet['retained_FP32_candidate_scores'])
        require(record['retained_FP32_candidate_vs_actor']==packet['retained_candidate_comparison'],'Retained candidate comparison differs')
        record['control_vs_retained_FP32_candidate']=comparisons(control,packet['retained_FP32_candidate_scores'])
        record['status']='control_comparison_complete'
    except Exception as error:record.update(status='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        torch.cuda.synchronize();signal.setitimer(signal.ITIMER_REAL,0)
        record.update(loading_seconds=loaded-began,worker_seconds=time.monotonic()-began,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),body_flags_restored=flags()==packet['original_body_flags'],
            scope='Native-only single retained542-ID/450-action same-body/head control; prior FP32 outputs reused unchanged, no serving or quality/update admission',wholecycle_admission=False)
        write(args.output/'native-control.json',record)


if __name__=='__main__':main()
