"""Build only the upstream CPU suffix cache and score causally visible drafts."""
import argparse
from collections import Counter, defaultdict
import heapq
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from inference_adk_qat_ngram_oracle import IMAGE, OUTPUT_SHA256, sha


def worker(spec,output):
    import numpy as np
    source,deps=Path('/source'),Path('/deps')
    for root,field in ((source,'upstream_files'),(deps,'build_dependency_files')):
        if any(sha(root/name)!=digest for name,digest in spec[field].items()):
            raise ValueError('Pinned CPU suffix source/build dependencies changed')
    inputs=Path('/inputs.jsonl')
    if sha(inputs)!=OUTPUT_SHA256:raise ValueError('Original target output records changed')
    package=output/'module_only/arctic_inference';(package/'suffix_decoding').mkdir(parents=True)
    for name in ('__init__.py','suffix_decoding/__init__.py','suffix_decoding/cache.py'):
        shutil.copyfile(source/'arctic_inference'/name,package/name)
    cmake=str(deps/'cmake/data/bin/cmake')
    commands=[[cmake,'-S',str(source/'csrc/suffix_decoding'),'-B',str(output/'build'),
        '-GNinja','-DCMAKE_MAKE_PROGRAM=/usr/local/bin/ninja','-DPython_EXECUTABLE=/usr/bin/python3',
        '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_LIBRARY_OUTPUT_DIRECTORY='+str(package/'suffix_decoding')],
        [cmake,'--build',str(output/'build'),'--parallel','2']]
    (output/'build_commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    with (output/'build.log').open('x') as log:
        for command in commands:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=150,check=True)
    importlib.invalidate_caches()
    from arctic_inference.suffix_decoding import SuffixDecodingCache
    cache=SuffixDecodingCache(max_tree_depth=24,max_cached_requests=16)
    cache.start_request('a',np.ones(32,dtype=np.int32));cache.add_active_response('a',[1])
    draft=cache.speculate('a',np.ones(16,dtype=np.int32),max_spec_tokens=8)
    assert draft.token_ids and len(draft.token_ids)<=8 and set(draft.token_ids)=={1}
    cache.stop_request('a');cache.evict_cached_response('a')
    cache.start_request('past',[]);cache.add_active_response('past',[1,2,3,4,5,6,7,8]*4);cache.stop_request('past')
    cache.start_request('current',[90,91]);cache.add_active_response('current',[1,2,3])
    draft=cache.speculate('current',np.array([1,2,3],dtype=np.int32),max_spec_tokens=8)
    assert draft.token_ids and draft.token_ids==[4,5,6,7,8,1,2,3][:len(draft.token_ids)]
    cache._global_tree.check_integrity();cache._local_trees['current'].check_integrity()
    cache.stop_request('current');cache.evict_cached_response('current');cache.evict_cached_response('past')
    assert not cache.active_requests and not cache.cached_requests
    assert 'torch' not in sys.modules
    (output/'CPU_controls.json').write_text(json.dumps(dict(passed=3,torch_imported=False))+'\n')
    groups=defaultdict(list);seen=set()
    with inputs.open() as stream:
        for line in stream:
            row=json.loads(line);key=(row['dataset'],row['index'])
            if key in seen:raise ValueError('Duplicate target item')
            seen.add(key);groups[row['rank']].append(row)
    if len(seen)!=1501 or set(groups)!=set(range(6)):raise ValueError('Incomplete original cohort/routing')
    counts=defaultdict(Counter);eligible_count=0;began=time.monotonic()
    for rank,records in sorted(groups.items()):
        cache=SuffixDecodingCache(max_tree_depth=24,max_cached_requests=10000);pending=[]
        for row in sorted(records,key=lambda r:(r['before_ns'],r['dataset'],r['index'])):
            if time.monotonic()-began>90:raise TimeoutError('Bounded suffix oracle exceeded90seconds')
            key=f"{row['dataset']}-{row['index']}"
            # Only responses known complete before this request began may enter
            # its global cache. Unknown concurrent partial responses are omitted.
            while pending and pending[0][0]<=row['before_ns']:
                finished,past_key,tokens=heapq.heappop(pending)
                assert finished<=row['before_ns'] and past_key!=key
                cache.start_request(past_key,[]);cache.add_active_response(past_key,tokens);cache.stop_request(past_key)
                eligible_count+=1
            prompt=row['prompt_token_ids'];target=row['reply']['choices'][0]['token_ids']
            if (prompt!=row['request']['prompt'] or not target or len(prompt)+len(target)>32768
                    or row['before_ns']>row['after_ns']):raise ValueError('Invalid original trajectory')
            cache.start_request(key,np.array(prompt,dtype=np.int32));cache.add_active_response(key,target[:1])
            stats=counts[row['dataset']];stats['items']+=1;stats['baseline_decode_passes']+=len(target)-1
            offset=1
            while offset<len(target):
                history=prompt+target[:offset];limit=min(8,32768-len(history)-1)
                draft=cache.speculate(key,np.asarray(history[-24:],dtype=np.int32),
                    max_spec_tokens=limit,max_spec_factor=1.,min_token_prob=.1).token_ids if limit>0 else []
                accepted=0
                for proposed,actual in zip(draft,target[offset:]):
                    if proposed!=actual:break
                    accepted+=1
                advance=min(accepted+1,len(target)-offset)
                stats['modeled_decode_passes']+=1;stats['proposed_tokens']+=len(draft)
                stats['accepted_draft_tokens']+=accepted;stats['terminal_bonus_omitted']+=accepted+1-advance
                stats[f'accepted_prefix_{accepted}']+=1
                cache.add_active_response(key,target[offset:offset+advance]);offset+=advance
            cache.stop_request(key);cache.evict_cached_response(key)
            heapq.heappush(pending,(row['after_ns'],key,target))
    assert all(c['baseline_decode_passes']==c['accepted_draft_tokens']+c['modeled_decode_passes']-
        c['terminal_bonus_omitted'] for c in counts.values())
    reports={name:dict(c,target_tokens_per_modeled_decode_pass=c['baseline_decode_passes']/c['modeled_decode_passes'],
        draft_token_acceptance=c['accepted_draft_tokens']/c['proposed_tokens'] if c['proposed_tokens'] else 0.) for name,c in counts.items()}
    extension=next((package/'suffix_decoding').glob('_C*.so'))
    result=dict(policy=dict(method='suffix',num_speculative_tokens=8,max_tree_depth=24,max_cached_requests=10000,
        max_spec_factor=1.,min_token_prob=.1),cohorts=reports,fully_completed_past_responses_ingested=eligible_count,
        original_outputs_sha256=OUTPUT_SHA256,CPU_controls_passed=3,extension_sha256=sha(extension),
        algorithm_seconds=time.monotonic()-began,torch_imported='torch' in sys.modules,
        scope='CPU-only upstream suffix cache diagnostic. Six independent caches preserve original GPU routing. '
        'Only other responses completed before the current request began enter its cache; current-prefix '
        'updates never contain future tokens, and its completed response is removed until its recorded '
        'completion becomes visible. Concurrent partial-response timing is unavailable and omitted. '
        'This conditional visibility model is not a performance bound or native concurrent replay. '
        'Ratios exclude target verification, drafting, padding and serving costs. No GPU inference, '
        'plugin activation, model/precision change, accuracy or MFU qualification.')
    (output/'readout.json').write_text(json.dumps(result,indent=2)+'\n')


def run(spec_path,output):
    spec=json.loads(spec_path.read_text());output=output.resolve()
    if not output.is_relative_to('/alex/gemma_swe_artifacts'):raise ValueError('Keep build/output on Alex')
    output.mkdir(parents=True,exist_ok=False)
    name='gemma-qat-suffix-oracle-'+str(os.getpid())
    command=['docker','run','--rm','--name',name,'--network','none','--cpus','2','--memory','3g',
        '--memory-swap','3g','--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '--env','NVIDIA_VISIBLE_DEVICES=void','--env','CUDA_VISIBLE_DEVICES=','--env','OMP_NUM_THREADS=1',
        '--env','OPENBLAS_NUM_THREADS=1','--env','PYTHONDONTWRITEBYTECODE=1',
        '--env','PYTHONPATH=/deps:/out/module_only:/code',
        '--mount',f'type=bind,src={Path(__file__).parent.resolve()},dst=/code,readonly',
        '--mount',f'type=bind,src={Path(spec["source"]).resolve()},dst=/source,readonly',
        '--mount',f'type=bind,src={Path(spec["deps"]).resolve()},dst=/deps,readonly',
        '--mount',f'type=bind,src={Path(spec["inputs"]).resolve()},dst=/inputs.jsonl,readonly',
        '--mount',f'type=bind,src={spec_path.resolve()},dst=/spec.json,readonly',
        '--mount',f'type=bind,src={output},dst=/out','--entrypoint','/usr/bin/python3',IMAGE,
        '/code/'+Path(__file__).name,'--worker','--spec','/spec.json','--output','/out']
    (output/'launch.json').write_text(json.dumps(command,indent=2)+'\n')
    try:
        with (output/'operation.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
    finally:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:worker(json.loads(args.spec.read_text()),args.output)
    else:run(args.spec,args.output)
