"""Default-off six-update exact-arithmetic SM120 attention AV checkpoint cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load,sha
from e2b_sft_critical_path_av_cache_config_resume_20261008 import require,fork_source


def plan_contract(prepared,plan):
    require(prepared['default_off'] is True and prepared['dispatch_admitted'] is False
        and plan['default_off'] is False and plan['dispatch_admitted'] is True and plan['hold_reason'] is None
        and set(plan)-set(prepared)=={'root_source_admission'},'Exact root SAC-cache source admission required')
    for key,value in prepared.items():
        if key not in ('default_off','dispatch_admitted','hold_reason','source_sha256'):
            require(plan[key]==value,'Protected AV-cache preparation differs: '+key)
    require(all(plan['source_sha256'].get(key)==value for key,value in prepared['source_sha256'].items()),'Frozen SAC source closure replaced/omitted')
    review=plan['root_source_admission']
    require(set(review)=={'path','sha256'} and plan['source_sha256'].get(review['path'])==review['sha256'], 'Root review must be source archived')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--cache-arm',choices=('native','av'));args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}');return
    require(args.cache_arm is not None,'One exact cache arm required')
    prepared_path=HERE/f'e2b-sft-critical-path-av-cache-resume-20261008-{args.cache_arm}-preparation-v1.json'
    admitted=HERE/f'e2b-sft-critical-path-av-cache-resume-20261008-{args.cache_arm}-admitted-plan-v2.json'
    require(args.plan.resolve()==admitted,'Exact prospective GPU plan path')
    plan=json.loads(args.plan.read_text());plan_contract(json.loads(prepared_path.read_text()),plan)
    require(plan['cache_arm']==args.cache_arm and plan['softmax_arm']=='forward_interleave'
        and plan['sft_arguments'][plan['sft_arguments'].index('--repeats')+1]=='6'
        and '--quality-inputs' not in plan['sft_arguments'] and '--profile' not in plan['sft_arguments'], 'Original selected six-update/no-heldout/no-profiler recipe')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Frozen source changed: '+path)
    import torch
    import selective_checkpointing
    from e2b_sft_critical_path_av_cache_config_resume_20261008 import configure as cached_configure
    rank=int(os.environ['LOCAL_RANK']);began=time.monotonic();torch.cuda.set_device(rank)
    capability=list(torch.cuda.get_device_capability(rank));active=args.cache_arm=='av' and rank in (0,1,5)
    require(os.environ['WORLD_SIZE']=='6' and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['uuids']
        and len(os.sched_getaffinity(0))==26 and capability==([12,0] if rank in (0,1,5) else [8,9]), 'Original full-six route/CPU/architecture')
    original=selective_checkpointing.configure;calls=0;metadata=None;completed=False
    def configure(text,mode):
        nonlocal calls,metadata
        calls+=1;require(calls==1 and mode=='mlp_window_capacity','Exactly one original SAC factory call')
        result=(cached_configure(text,mode,plan['cache_source'],plan['source_sha256'][plan['cache_source']]) if active else original(text,mode))
        metadata=result[1];return result
    try:
        selective_checkpointing.configure=configure
        wrapper=load(plan['softmax_entry'],'_e2b_av_cache_selected_softmax')
        sys.argv=[plan['softmax_entry'],'--run','--plan',str(args.plan),'--softmax-arm','forward_interleave','--output',str(args.output)]
        wrapper.main()
        require(calls==1 and metadata is not None,'Original SFT checkpoint context installed exactly once')
        if active:
            counts=metadata['attention_av_cache']['counts'];require(counts['saved_calls']==counts['reused_calls']==245,'Original7passes×35 AV save/replay count')
        require(torch.cuda.max_memory_reserved(rank)<=(30 if rank in (0,1,5) else 23)*2**30,'Original per-board memory cap')
        completed=True
    finally:
        selective_checkpointing.configure=original
        args.output.mkdir(parents=True,exist_ok=True)
        witness=dict(schema='e2b_sft_attention_av_cache_runtime_v1',rank=rank,cache_arm=args.cache_arm,completed=completed,
            candidate_active=active,configure_calls=calls,capability=capability,UUID=str(torch.cuda.get_device_properties(rank).uuid),
            plan_sha256=sha(args.plan),entry_sha256=sha(__file__),original_configure_restored=selective_checkpointing.configure is original,
            original_SFT_source_forks=0,original_SAC_source_sha256=sha(plan['cache_source']),
            executed_SAC_source_fork_sha256=hashlib.sha256(fork_source(Path(plan['cache_source']).read_text()).encode()).hexdigest() if active else None,
            attention_av_cache=metadata.get('attention_av_cache') if metadata else None,
            peak_reserved_GPU_bytes=torch.cuda.max_memory_reserved(rank),peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(rank),wall_seconds=time.monotonic()-began,
            NCCL_closed=not torch.distributed.is_initialized(),cast_or_clone_added=False,automatic_promotion=False)
        with (args.output/f'attention-av-cache-runtime-rank{rank}.json').open('x') as stream:json.dump(witness,stream,indent=2,allow_nan=False);stream.write('\n')


if __name__=='__main__':main()
