"""Native GPU2 continuation for immutable v1 actual HTTP actions; no actor replay."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packet',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();packet=json.loads(args.packet.read_text());args.output.mkdir(exist_ok=True)
    original=module(HERE/'e2b_actor_density_v1.py','_density_original_http_contract')
    original.packet_gate(packet['original_packet'])
    for path,digest in packet['source_sha256'].items():original.require(original.sha(path)==digest,'Continuation source/capture changed: '+path)
    original.inherited_leases((2,));original.require(os.environ.get('CUDA_VISIBLE_DEVICES')==original.UUIDS[2],'Only physicalGPU2 visible')
    original.require(len(os.sched_getaffinity(0))==4,'Continuation needs exactly four assigned CPU cores')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4);torch.cuda.set_device(0);began=time.monotonic()
    helper=module(HERE/'e2b_grpo_native_v2.py','_density_native_factory_without_accelerate')
    policy=helper.make_policy(device='cuda:0');policy.eval();loaded=time.monotonic()
    params={name:p for name,p in policy.named_parameters() if p.requires_grad}
    cases=json.loads(Path(packet['actual_cases']).read_text());rows=[]
    for mode in ('base','adapter'):
        if mode=='adapter':
            weights={name.removeprefix('module.'):v for name,v in load_file(packet['original_packet']['adapter']['source_full_adapters'],device='cpu').items()}
            original.require(set(weights)==set(params),'Native adapter topology differs')
            with torch.no_grad():
                for name,p in params.items():p.copy_(weights[name])
        for item in cases:
            if item['mode']!=mode:continue
            segment=helper.objective.Segment.from_dict(item['segment'])
            prefix=len(segment.input_ids)-segment.action_count
            original.require(segment.action_mask==tuple([False]*prefix+[True]*segment.action_count),'Original prompt/action mask differs')
            with torch.no_grad():scores=helper.score_selected_actions(policy,segment).float().cpu().tolist()
            generated=original.comparisons(item['actor_generated_logprobs'],scores)
            prompt=original.comparisons(item['actor_prompt_logprobs'],scores)
            rows.append({'mode':mode,'case':item['case'],'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
                'positions':[i for i,active in enumerate(segment.action_mask) if active],'actor_generated_vs_native':generated,
                'actor_prompt_vs_native':prompt,'passed':generated['passed'] and prompt['passed']})
            if not rows[-1]['passed']:break
        if rows and not rows[-1]['passed']:break
    torch.cuda.synchronize();wall=time.monotonic()-began
    original.require(torch.cuda.max_memory_reserved()<=22528*2**20,'Native allocator exceeded predeclared GPU memory cap')
    result={'kind':'e2b_density_native_continuation_v2','status':'density_pilot_pass' if len(rows)==len(cases) and all(r['passed'] for r in rows) else 'density_pilot_rejected',
        'rows':rows,'expected_rows':len(cases),'completed_rows':len(rows),'thresholds':packet['original_packet']['thresholds'],
        'physical_gpu':2,'uuid':original.UUIDS[2],'GPU6_excluded':True,'torch':torch.__version__,'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'native_loading_seconds':loaded-began,'native_worker_seconds':wall,'original_capture_queue_seconds':packet['original_capture_queue_seconds'],
        'composite_original_queue_plus_native_worker_seconds':packet['original_capture_queue_seconds']+wall,
        'source_sha256':packet['source_sha256'],'reused_HTTP_captures':True,'actor_replayed':False,'optimizer_steps':0,
        'constructor_change':'Native BF16 CPU from_pretrained then explicit .to(cuda:0); no accelerate dependency or scoring/math change',
        'resident_actor_adapter_bytes_verified':False,'effective_sampler_tap_measured':False,
        'scope':'Four same-returned-action HTTP generated/prompt scores vs native BF16 teacher forcing. No GRPO update, rollout/reward, quality, effective sampler or32k admission'}
    original.write(args.output/'native-continuation.json',result);print(json.dumps({'status':result['status'],'rows':len(rows),'output':str(args.output/'native-continuation.json')}))
    raise SystemExit(0 if result['status']=='density_pilot_pass' else 1)


if __name__=='__main__':main()
