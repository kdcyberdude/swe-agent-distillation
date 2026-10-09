"""ONE GPU1SM120 same542-ID/450-score replay; native body/default controls."""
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
    packet=json.loads(args.packet.read_text());inherited_leases((1,))
    require(os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[1] and len(os.sched_getaffinity(0))==4,'Only physicalGPU1/four admitted CPU cores')
    for path,digest in packet['source_sha256'].items():require(sha(path)==digest,'Pinned source/evidence changed: '+path)
    args.output.mkdir(exist_ok=True);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('80s SM120 native diagnostic deadline')))
    signal.setitimer(signal.ITIMER_REAL,80)
    import torch
    import e2b_grpo_native_v3 as native
    from e2b_attention_candidate_v1_integration import installed_attention
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(24*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=lambda:[getattr(owner,key) for owner,key in native.PRECISION_FLAGS]
    require(flags()==packet['original_body_flags']==[False,True,True,True], 'Same original default BF16 body controls required')
    require(list(torch.cuda.get_device_capability(0))==packet['expected_SM']==[12,0], 'Same SM120 architecture as captured actor')
    checkpoint=Path(packet['checkpoint_identity']['path']);stat=checkpoint.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==packet['checkpoint_identity']['stat'],'Frozen full checkpoint identity required')
    policy=native.make_policy(device='cuda:0');policy.eval();loaded=time.monotonic()
    require(len(policy.adapter_target_names)==50 and all(bool((p==0).all()) for n,p in policy.named_parameters()
        if n.endswith('lora_B.weight')), 'Same seeded zeroB native policy required')
    segment=native.objective.Segment.from_dict(packet['segment'])
    require(len(segment.input_ids)==542 and segment.action_count==450 and list(segment.action_mask)==[False]*92+[True]*450,
            'Same retained542IDs/450masked action scores required')
    record={'schema':'e2b_actual_chat_SM120_native_v1','physical_gpu':1,'UUID':UUIDS[1],
        'SM':list(torch.cuda.get_device_capability(0)),'GPU_name':torch.cuda.get_device_name(0),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'packet_sha256':sha(args.packet),
        'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
        'original_body_flags':flags(),'source_candidate_request_id':packet['request_id'],
        'actor_restarted':False,'new_generation':False,'optimizer_steps':0,'SM89_replayed':False,
        'selected_head_chunks':[128,128,128,66],'gradient_qualification':False}
    calls=[]
    try:
        with torch.no_grad(),installed_attention() as calls:
            scores=native.score_selected_actions(policy,segment,chunk_size=128).cpu().tolist()
            require(flags()==packet['original_body_flags'] and len(scores)==450, 'Original controls and same450scores required')
            require(len(calls)==35 and [c['layer_idx'] for c in calls]==list(range(35)), 'Same35 actual eager attention calls')
            for call in calls:
                dim=call['head_dim']
                require(call['Q_shape']==[1,8,542,dim] and call['K_shape']==call['V_shape']==[1,1,542,dim]
                    and call['mask_shape']==[1,1,542,542] and call['GQA_groups']==8 and call['scale']==1.
                    and call['dropout']==0., 'Retained monolithic attention geometry differs')
        record['SM120_scores']=scores;record['SM120_vs_actor']=comparisons(packet['actor_scores'],scores)
        record['retained_SM89_vs_actor']=comparisons(packet['actor_scores'],packet['SM89_scores'])
        require(record['retained_SM89_vs_actor']==packet['retained_SM89_comparison'], 'Retained original450comparison changed')
        record['SM120_vs_SM89']=comparisons(packet['SM89_scores'],scores)
        record['status']='SM120_native_comparison_complete'
    except Exception as error:record.update(status='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        torch.cuda.synchronize();signal.setitimer(signal.ITIMER_REAL,0)
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        record.update(actual_attention_calls=calls,loading_seconds=loaded-began,worker_seconds=time.monotonic()-began,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),body_flags_restored=flags()==packet['original_body_flags'],
            attention_restored=gemma.eager_attention_forward.__name__=='eager_attention_forward',config_use_cache=policy.config.use_cache,
            scope='Same542-ID/450-action basezeroB nativeV3 defaultBF16body+FP32attention/head128chunks on physicalGPU1SM120; retained actorGPU0SM120 and nativeGPU2SM89 reused unchanged. Architecture/native kernel dispatch diagnostic only; no actor/SM89 repeat/reference/trace/optimizer/adapter/gradient/quality/cycle admission.',
            wholecycle_admission=False)
        write(args.output/'SM120-native.json',record)


if __name__=='__main__':main()
