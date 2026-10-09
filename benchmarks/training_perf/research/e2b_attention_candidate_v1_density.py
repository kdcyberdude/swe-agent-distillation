"""Native-only fixed-token attention arithmetic screen; retained actor scores."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    from e2b_actor_density_v1 import inherited_leases,UUIDS,sha,write,comparisons
    packet=json.loads(args.packet.read_text());inherited_leases((2,))
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and len(os.sched_getaffinity(0))==4
    for path,digest in packet['source_sha256'].items():assert sha(path)==digest
    assert sha(ROOT/'models/gemma-4-E2B-it/model.safetensors')==packet['full_checkpoint_sha256']
    args.output.mkdir(parents=True,exist_ok=True);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('80s fixedtoken deadline')))
    signal.setitimer(signal.ITIMER_REAL,80)
    import torch
    import e2b_grpo_native_v3 as native
    from e2b_attention_candidate_v1_integration import installed_attention
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(21*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=lambda:[getattr(owner,key) for owner,key in native.PRECISION_FLAGS]
    initial_flags=flags();assert initial_flags==[False,True,True,True]
    policy=native.make_policy(device='cuda:0');policy.eval();loaded=time.monotonic()
    assert policy.config._attn_implementation=='eager' and policy.config.use_cache is False
    assert len(policy.adapter_target_names)==50 and all(bool((p==0).all()) for name,p in policy.named_parameters() if name.endswith('lora_B.weight'))
    segment=native.objective.Segment.from_dict(packet['segment']);assert len(segment.input_ids)==123 and segment.action_count==32
    record={'schema':'e2b_fixedtoken_FP32_attention_density_v1','physical_gpu':2,'UUID':UUIDS[2],
        'SM':list(torch.cuda.get_device_capability(0)),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'packet_sha256':sha(args.packet),'full_checkpoint_sha256':packet['full_checkpoint_sha256'],
        'body_precision_flags':initial_flags,'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
        'source_actor_request_id':packet['source_actor_request_id'],'source_actor_scores':packet['actor_scores'],
        'optimizer_steps':0,'actor_restarted':False,'new_tokens_generated':False,'training_quality':'UNMEASURED',
        'scope':'ONE retained base request123IDs/32actions, default BF16 body and nativeV3 FP32 head; prospective FP32 attention precision only; no broader density/admission'}
    try:
        with torch.no_grad():control=native.score_selected_actions(policy,segment).cpu().tolist()
        record['original_native_control_scores']=control
        record['native_control_reproduces_retained_reference']=control==packet['retained_native_scores']
        record['native_control_vs_retained_reference']=comparisons(packet['retained_native_scores'],control)
        with installed_attention() as calls,torch.no_grad():candidate=native.score_selected_actions(policy,segment).cpu().tolist()
        record['candidate_attention_call_metadata']=calls
        assert [call['layer_idx'] for call in calls]==list(range(35))
        assert all(call['Q_shape'][-2]==call['K_shape'][-2]==123 and call['scale']==1. and call['dropout']==0. for call in calls)
        record['candidate_scores']=candidate
        record['native_vs_actual_actor']=comparisons(packet['actor_scores'],control)
        record['candidate_vs_actual_actor']=comparisons(packet['actor_scores'],candidate)
        record['candidate_vs_native_diagnostic']=comparisons(control,candidate)
        record['status']='fixed_case_density_pass' if record['candidate_vs_actual_actor']['passed'] and record['native_control_vs_retained_reference']['passed'] else 'fixed_case_density_fail'
        assert flags()==initial_flags,'Body precision changed'
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        assert gemma.eager_attention_forward.__name__=='eager_attention_forward'
        record['attention_override_restored']=True
    except Exception as error:
        record.update(status='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        torch.cuda.synchronize();signal.setitimer(signal.ITIMER_REAL,0)
        record.update(native_loading_seconds=loaded-began,worker_seconds=time.monotonic()-began,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),precision_flags_restored=flags()==initial_flags,
            wholebody_or_fullcycle_admission=False)
        write(args.output/'fixedtoken-density.json',record)


if __name__=='__main__':main()
