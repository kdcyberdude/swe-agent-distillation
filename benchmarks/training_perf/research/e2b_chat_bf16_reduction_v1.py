"""ONE same542-ID450score replay changing BF16 reduction permission only."""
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
    signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('80s BF16 reduction diagnostic deadline')))
    signal.setitimer(signal.ITIMER_REAL,80)
    import torch
    import e2b_grpo_native_v3 as native
    from e2b_attention_candidate_v1_integration import installed_attention
    from e2b_chat_bf16_reduction_v1_flags import disabled_bf16_reduction
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(21*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=lambda:[getattr(owner,key) for owner,key in native.PRECISION_FLAGS]
    split_flags=lambda:[getattr(torch.backends.cuda.matmul,'allow_'+dtype+'_reduced_precision_reduction_split_k') for dtype in ('fp16','bf16')]
    require(flags()==packet['original_body_flags']==[False,True,True,True], 'Same original body controls required')
    require(split_flags()==[True,True], 'Original Torch2.13 splitK permissions required')
    require(list(torch.cuda.get_device_capability(0))==[8,9], 'Same SM89 learner required')
    checkpoint=Path(packet['checkpoint_identity']['path']);stat=checkpoint.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==packet['checkpoint_identity']['stat'],'Frozen full checkpoint identity required')
    policy=native.make_policy(device='cuda:0');policy.eval();loaded=time.monotonic()
    require(len(policy.adapter_target_names)==50 and all(bool((p==0).all()) for n,p in policy.named_parameters()
        if n.endswith('lora_B.weight')), 'Same seeded zeroB native policy required')
    segment=native.objective.Segment.from_dict(packet['segment'])
    require(len(segment.input_ids)==542 and segment.action_count==450 and list(segment.action_mask)==[False]*92+[True]*450,
            'Same retained542IDs/450masked action scores required')
    record={'schema':'e2b_actual_chat_bf16_reduction_control_v1','physical_gpu':2,'UUID':UUIDS[2],
        'SM':list(torch.cuda.get_device_capability(0)),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'packet_sha256':sha(args.packet),'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
        'original_body_flags':flags(),'original_splitK_flags':split_flags(),'source_candidate_request_id':packet['request_id'],
        'actor_restarted':False,'new_generation':False,'optimizer_steps':0,'default_replayed':False,
        'selected_head_chunks':[128,128,128,66],'gradient_qualification':False}
    calls=[]
    try:
        with torch.no_grad(),disabled_bf16_reduction(native.PRECISION_FLAGS),installed_attention() as calls:
            record['active_body_flags']=flags()
            record['active_splitK_flags']=split_flags()
            scores=native.score_selected_actions(policy,segment,chunk_size=128).cpu().tolist()
            require(flags()==[False,True,True,False] and split_flags()==[True,True] and len(scores)==450, 'Soleflag control and same450scores required')
            require(len(calls)==35 and [c['layer_idx'] for c in calls]==list(range(35)), 'Same35 actual eager attention calls')
            for call in calls:
                dim=call['head_dim']
                require(call['Q_shape']==[1,8,542,dim] and call['K_shape']==call['V_shape']==[1,1,542,dim]
                    and call['mask_shape']==[1,1,542,542] and call['GQA_groups']==8 and call['scale']==1.
                    and call['dropout']==0., 'Retained monolithic attention geometry differs')
        record['strict_BF16_scores']=scores;record['strict_BF16_vs_actor']=comparisons(packet['actor_scores'],scores)
        record['retained_default_FP32_vs_actor']=comparisons(packet['actor_scores'],packet['default_FP32_scores'])
        require(record['retained_default_FP32_vs_actor']==packet['retained_default_comparison'], 'Retained default450comparison changed')
        record['strict_BF16_vs_default_FP32']=comparisons(packet['default_FP32_scores'],scores)
        record['status']='BF16_reduction_control_complete'
    except Exception as error:record.update(status='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        torch.cuda.synchronize();signal.setitimer(signal.ITIMER_REAL,0)
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        record.update(actual_attention_calls=calls,loading_seconds=loaded-began,worker_seconds=time.monotonic()-began,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),body_flags_restored=flags()==packet['original_body_flags'],
            splitK_flags_restored=split_flags()==record['original_splitK_flags'],
            attention_restored=gemma.eager_attention_forward.__name__=='eager_attention_forward',
            config_use_cache=policy.config.use_cache,
            scope='Same542-ID/450-action monolithic basezeroB nativeV3 score geometry+FP32attention/head128chunks; only body BF16 reduced precision permission disabled for this pass. No actor/default replay/reference/tensortrace/optimizer; no adapter/gradient/quality/cycle admission.',
            wholecycle_admission=False)
        write(args.output/'bf16-reduction-control.json',record)


if __name__=='__main__':main()
