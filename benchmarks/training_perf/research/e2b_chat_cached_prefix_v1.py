"""One retained45-action cached teacher-forcing diagnostic; no actor or update."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

from e2b_actor_density_v1 import UUIDS,require,sha,write,comparisons,inherited_leases


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    packet=json.loads(args.packet.read_text());inherited_leases((2,))
    require(os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and len(os.sched_getaffinity(0))==4,'Only GPU2/four admitted CPU cores')
    for path,digest in packet['source_sha256'].items():require(sha(path)==digest,'Pinned source/evidence changed: '+path)
    args.output.mkdir(exist_ok=True);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('80s cached diagnostic deadline')))
    signal.setitimer(signal.ITIMER_REAL,80)
    import torch
    import e2b_grpo_native_v3 as native
    from e2b_attention_candidate_v1_integration import installed_attention
    from e2b_chat_cached_prefix_v1_policy import CachedPrefix
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(21*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=lambda:[getattr(owner,key) for owner,key in native.PRECISION_FLAGS]
    require(flags()==packet['original_body_flags']==[False,True,True,True], 'Same original BF16 body flags required')
    require(list(torch.cuda.get_device_capability(0))==[8,9], 'Actual SM89 learner required')
    checkpoint=Path(packet['checkpoint_identity']['path']);stat=checkpoint.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==packet['checkpoint_identity']['stat'],'Frozen full checkpoint identity required')
    policy=native.make_policy(device='cuda:0');policy.eval();loaded=time.monotonic()
    require(len(policy.adapter_target_names)==50 and all(bool((p==0).all()) for n,p in policy.named_parameters()
        if n.endswith('lora_B.weight')), 'Same seeded zeroB native policy required')
    segment=native.objective.Segment.from_dict(packet['segment'])
    require(len(segment.input_ids)==137 and segment.action_count==45 and list(segment.action_mask)==[False]*92+[True]*45,
            'Only same retained92+45 masked action IDs')
    record={'schema':'e2b_actual_chat_cached_prefix_v1','physical_gpu':2,'UUID':UUIDS[2],
        'SM':list(torch.cuda.get_device_capability(0)),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'packet_sha256':sha(args.packet),'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
        'original_body_flags':flags(),'source_candidate_request_id':packet['request_id'],
        'actor_restarted':False,'new_generation':False,'optimizer_steps':0,'monolithic_replayed':False}
    cached=None
    try:
        with torch.no_grad(),installed_attention() as calls:
            cached=CachedPrefix(policy,calls,list(segment.input_ids))
            scores=native.score_selected_actions(cached,segment).cpu().tolist()
            require(cached.finished and calls==[] and len(scores)==45, 'All cached calls consumed and45 scores required')
        record['cached_scores']=scores;record['cached_vs_actor']=comparisons(packet['actor_scores'],scores)
        record['retained_monolithic_FP32_vs_actor']=comparisons(packet['actor_scores'],packet['monolithic_FP32_scores'])
        record['retained_monolithic_native_vs_actor']=comparisons(packet['actor_scores'],packet['monolithic_native_scores'])
        record['cached_vs_monolithic_FP32']=comparisons(packet['monolithic_FP32_scores'],scores)
        record['status']='cached_prefix_comparison_complete'
    except Exception as error:record.update(status='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        torch.cuda.synchronize();signal.setitimer(signal.ITIMER_REAL,0)
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        record.update(steps=[] if cached is None else cached.steps,loading_seconds=loaded-began,
            worker_seconds=time.monotonic()-began,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            body_flags_restored=flags()==packet['original_body_flags'],config_use_cache=policy.config.use_cache,
            attention_restored=gemma.eager_attention_forward.__name__=='eager_attention_forward',
            scope='45 saved actions from one failed450-action base chat; actualHFcache prefill92+44 saved1token calls, unchangedBF16body/qualifiedFP32attention/head, forward-only attribution. No cache eviction, generation, quality, optimizer or cycle admission.',
            wholecycle_admission=False)
        write(args.output/'cached-prefix.json',record)


if __name__=='__main__':main()
