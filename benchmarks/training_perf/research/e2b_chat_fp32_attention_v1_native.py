"""Two captured chats, nativeV3 head/default body with FP32 attention only."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

from e2b_actor_density_v1 import ROOT, UUIDS, require, sha, write, comparisons, inherited_leases
from e2b_chat_fp32_attention_v1_protocol import ARITHMETIC


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();packet=json.loads(args.packet.read_text());cases=json.loads(args.input.read_text())
    inherited_leases((0,2));require(os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and
        len(os.sched_getaffinity(0))==4,'NativeGPU2/four inherited cores required')
    for path,digest in packet['source_sha256'].items():require(sha(path)==digest,'Frozen source changed: '+path)
    require(len(cases)==2 and [r['mode'] for r in cases]==['base','adapter'],'Exactly two frozen actual chats required')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *unused:(_ for _ in ()).throw(RuntimeError('80s native budget')))
    signal.setitimer(signal.ITIMER_REAL,80)
    import torch
    from safetensors.torch import load_file
    import e2b_grpo_native_v3 as native
    from e2b_attention_candidate_v1_integration import installed_attention
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(21*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=lambda:[getattr(owner,key) for owner,key in native.PRECISION_FLAGS]
    initial=flags();require(initial==[False,True,True,True],'Original body flags required')
    policy=native.make_policy(device='cuda:0');policy.eval();loaded=time.monotonic()
    parameters={name:p for name,p in policy.named_parameters() if p.requires_grad}
    require(len(parameters)==100 and len(policy.adapter_target_names)==50 and
        all(bool((p==0).all()) for n,p in parameters.items() if n.endswith('lora_B.weight')),'Native zeroB topology differs')
    record={'schema':'e2b_actual_chat_FP32_attention_native_v1','arithmetic_mode':ARITHMETIC,
        'physical_gpu':2,'UUID':UUIDS[2],'SM':list(torch.cuda.get_device_capability(0)),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'packet_sha256':sha(args.packet),'input_sha256':sha(args.input),
        'original_body_flags':initial,'rows':[],'optimizer_steps':0,'training_quality':'UNMEASURED'}
    try:
        for row in cases:
            if row['mode']=='adapter':
                source=packet['original_packet']['adapter'];require(sha(source['source_full_adapters'])==source['source_full_adapters_sha256'],'Adapter source changed')
                weights={n.removeprefix('module.'):t for n,t in load_file(source['source_full_adapters'],device='cpu').items()}
                require(set(weights)==set(parameters),'Full adapter name binding differs')
                with torch.no_grad():
                    for name,parameter in parameters.items():
                        require(parameter.shape==weights[name].shape and parameter.dtype==weights[name].dtype,'Native adapter shape/dtype differs')
                        parameter.copy_(weights[name].to(parameter.device))
                require(any(bool(torch.count_nonzero(p)) for n,p in parameters.items() if n.endswith('lora_B.weight')),'Nonzero adapter not loaded')
                del weights
            segment=native.objective.Segment.from_dict(row['segment'])
            with installed_attention() as calls,torch.no_grad():scores=native.score_selected_actions(policy,segment).cpu().tolist()
            require([call['layer_idx'] for call in calls]==list(range(35)) and flags()==initial,'Attention coverage/body flags differ')
            comparison=comparisons(row['actor_scores'],scores)
            record['rows'].append({'mode':row['mode'],'case':row['case'],'request_id':row['request_id'],
                'prompt_tokens':row['prompt_tokens'],'generated_tokens':segment.action_count,
                'resum_segment_index':segment.resum_segment_index,'comparison':comparison,
                'attention_calls':calls,'exact_selected_mask':list(segment.action_mask),
                'native_adapter_source_sha256':None if row['mode']=='base' else source['source_full_adapters_sha256']})
            if not comparison['passed']:break
        record['all_passed']=len(record['rows'])==2 and all(r['comparison']['passed'] for r in record['rows'])
        record['status']='two_chat_density_pass' if record['all_passed'] else 'two_chat_density_rejected'
    except Exception as error:
        record.update(status='failed',all_passed=False,error=type(error).__name__+': '+str(error));raise
    finally:
        torch.cuda.synchronize();signal.setitimer(signal.ITIMER_REAL,0)
        record.update(loading_seconds=loaded-began,worker_seconds=time.monotonic()-began,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),body_flags_restored=flags()==initial,
            wholecycle_admission=False)
        require(record['peak_reserved_bytes']<=21*2**30,'Native allocated memory cap exceeded')
        write(args.output,record)


if __name__=='__main__':main()
