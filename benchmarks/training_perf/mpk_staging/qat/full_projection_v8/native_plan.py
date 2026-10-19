"""Exact integer B1 native Marlin stripe/reduction plan, CPU source contract only."""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json,math
NATIVE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin')
def ceildiv(a,b):return (a+b-1)//b
def cache_bytes(k,n,threads):
    # marlin.cu get_kernel_cache_size, BF16A/int4B/group32/noZP, stages4/Mblock1.
    b=4*k*n//8*4;red=16*(n+8)*2;bias=n*2
    temporary=max(b,red,min(b,red)+bias)
    return temporary+4*16*k*2+4*ceildiv(k,32)*n*2

def configuration(N,K,sms,shared_limit=101376):
    if N%64 or K%128 or N<64 or K<128 or sms<1:raise ValueError('Original B1 projection shape/device metadata required')
    configs=((128,128,256),(64,128,128),(128,64,128))
    viable=[c for c in configs if K%c[0]==0 and N%c[1]==0 and cache_bytes(*c)<=shared_limit-512]
    if not viable:raise ValueError('No supported pinned native B1 source configuration')
    selected=viable[0]
    if N//selected[1]*4<=sms and cache_bytes(128,64,128)<=shared_limit:selected=(128,64,128)
    return dict(thread_K=selected[0],thread_N=selected[1],threads=selected[2],stages=4,cache_bytes=cache_bytes(*selected),grid=sms,source_kernel_availability='Generator includes BF16/uint4b8/group2/Mblock.5 variants; exact runtime selection must still be retained')

def plan(N,K,sms,shared_limit=101376):
    cfg=configuration(N,K,sms,shared_limit);kt=K//cfg['thread_K'];nt=N//cfg['thread_N']
    part2=nt;part1=0
    if nt>sms:
        part2=nt%sms
        if part2*3<=sms:part2+=sms
        part1=(nt-part2)//sms
    iterations=ceildiv(kt*part2,sms)
    chunks=[]
    for block in range(sms):
        for repeat in range(part1):
            col=block+repeat*sms
            chunks.append(dict(native_CTA=block,output_tile=col,K_begin=0,K_end=K,slice_idx=0,slice_count=1,part=1))
        # native init_part2_slice source: stripe starts at iters*block.
        begin=iterations*block;end=min(iterations*(block+1),kt*part2)
        while begin<end:
            col,row=divmod(begin,kt);length=min(end-begin,kt-row)
            col_first=iterations*ceildiv(kt*col,iterations);col_off=col_first-kt*col
            count=ceildiv(kt-col_off,iterations)+(1 if col_off>0 else 0)
            delta=iterations*block-col_first
            if delta<0 or (col_off==0 and delta==0):index=count-1
            else:index=count-1-delta//iterations-(1 if col_off>0 else 0)
            chunks.append(dict(native_CTA=block,output_tile=nt-part2+col,K_begin=row*cfg['thread_K'],K_end=(row+length)*cfg['thread_K'],slice_idx=index,slice_count=count,part=2))
            begin+=length
    reductions=[]
    for col in range(nt):
        members=[x for x in chunks if x['output_tile']==col]
        members.sort(key=lambda c:c['K_begin'])
        if not members or members[0]['K_begin']!=0 or members[-1]['K_end']!=K or any(a['K_end']!=b['K_begin'] for a,b in zip(members,members[1:])):raise ValueError('Native stripe planner failed exact K coverage')
        order=sorted(members,key=lambda c:c['slice_idx'])
        if [x['slice_idx'] for x in order]!=list(range(len(order))) or any(x['slice_count']!=len(order) for x in order):raise ValueError('Native slice index/count mismatch')
        reductions.append(dict(output_tile=col,ordered_native_CTAs=[x['native_CTA'] for x in order],ordered_K_ranges=[[x['K_begin'],x['K_end']] for x in order],native_reducer='thread_block_reduce then locked FP32 C_tmp partial+previous, lastslice BF16 output'))
    return dict(M=1,N=N,K=K,config=cfg,chunks=chunks,reductions=reductions)

def require_current_MPK_support(native_plan):
    reasons=[]
    if native_plan['config']['threads']!=128:reasons.append('Native256thread CTA cannot run in unchanged SM89/SM120 MPK128thread worker')
    if any(c['slice_count']>1 for c in native_plan['chunks']):reasons.append('Missing native virtualCTA stripe partials and exact locked FP32 reduction topology; native locks can deadlock under arbitrary bounded worker scheduling')
    reasons.append('Task126 registration accepts onlyM1N64K128; fullK originalMarlin task and repacked-layout binding absent')
    raise NotImplementedError('; '.join(reasons))
