"""CPU-only ngram acceptance diagnostic on retained QAT output token IDs."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
OUTPUT_SHA256='37685e0ec0d147899a7a84860ad760e6aada5f4ecde7786df0616e90699f9cd3'
NATIVE_SHA256='5051e1bca645fe4befec0a6340f0dfc169fbcbe070ac1da508b72f8ee9c91736'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def worker(inputs,output):
    import numpy as np
    from numba import jit
    native=Path('/usr/local/lib/python3.12/dist-packages/vllm/v1/spec_decode/ngram_proposer.py')
    if sha(native)!=NATIVE_SHA256 or sha(inputs)!=OUTPUT_SHA256:
        raise ValueError('Original native proposer or retained target outputs changed')
    # Compile only this trusted, checksum-pinned pure native function. Importing
    # the containing vLLM module would unnecessarily import Torch/CUDA.
    tree=ast.parse(native.read_text())
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef)
        and node.name=='_find_longest_matched_ngram_and_propose_tokens')
    scope=dict(np=np,jit=jit)
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(native),'exec'),scope)
    propose=scope[function.name]
    call=lambda ids,limit=32768:propose(np.asarray(ids,dtype=np.int32),2,5,limit,4).tolist()
    assert call([1,2,3,4,1,2])==[3,4,1,2]
    assert call([1,2,3])==[]
    assert call([1,2,3,4,1,2],6)==[]
    cohorts=defaultdict(Counter);seen=set()
    with inputs.open() as stream:
        for line in stream:
            row=json.loads(line);key=(row['dataset'],row['index'])
            if key in seen:raise ValueError('Duplicate benchmark item')
            seen.add(key)
            prompt=row['prompt_token_ids'];target=row['reply']['choices'][0]['token_ids']
            if prompt!=row['request']['prompt'] or not target or len(prompt)+len(target)>32768:
                raise ValueError('Missing or changed original context/token IDs')
            counts=cohorts[row['dataset']];counts['items']+=1
            counts['retained_output_tokens']+=len(target);counts['baseline_decode_passes']+=len(target)-1
            offset=1
            while offset<len(target):
                drafts=call(prompt+target[:offset]);accepted=0
                for draft,actual in zip(drafts,target[offset:]):
                    if draft!=actual:break
                    accepted+=1
                advance=min(accepted+1,len(target)-offset)
                counts['modeled_decode_passes']+=1;counts['proposed_tokens']+=len(drafts)
                counts['accepted_draft_tokens']+=accepted
                counts['passes_with_drafts']+=bool(drafts)
                counts[f'accepted_prefix_{accepted}']+=1
                offset+=advance
    if len(seen)!=1501:raise ValueError('Require complete original1501-item cohort')
    if 'torch' in sys.modules:raise ValueError('CPU diagnostic imported Torch unexpectedly')
    reports={}
    for name,counts in cohorts.items():
        reports[name]=dict(counts,
            target_tokens_per_modeled_decode_pass=counts['baseline_decode_passes']/counts['modeled_decode_passes'],
            draft_token_acceptance=counts['accepted_draft_tokens']/counts['proposed_tokens'] if counts['proposed_tokens'] else 0.)
    result=dict(native_proposer_sha256=NATIVE_SHA256,original_outputs_sha256=OUTPUT_SHA256,
        native_function_controls_passed=3,policy=dict(method='ngram',num_speculative_tokens=4,prompt_lookup_min=2,prompt_lookup_max=5,max_model_len=32768),cohorts=reports,
        scope='Offline conditional token-match diagnostic on frozen functional QAT outputs. No model '
        'inference, regrading, output sampling or serving change. The native proposer sees only the '
        'original prompt and already-generated target prefix; future target tokens score proposals '
        'only. End-of-record credit is capped to retained tokens. Ratios count serial decode passes '
        'and exclude extra verification arithmetic, proposal CPU cost, padding and serving effects; '
        'they are not a throughput/MFU forecast, quality pass or ADK workload result.')
    (output/'readout.json').write_text(json.dumps(result,indent=2)+'\n')


def run(inputs,output):
    output=output.resolve()
    if not output.is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Keep generated diagnostic output on the artifact disk')
    output.mkdir(parents=True,exist_ok=False)
    name='gemma-qat-ngram-oracle-'+str(os.getpid())
    command=['docker','run','--rm','--name',name,'--network','none','--cpus','1','--memory','768m',
        '--memory-swap','768m','--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '--env','NVIDIA_VISIBLE_DEVICES=void','--env','CUDA_VISIBLE_DEVICES=',
        '--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1','--env','NUMBA_NUM_THREADS=1',
        '--env','PYTHONDONTWRITEBYTECODE=1','--env','NUMBA_CACHE_DIR=/out/cache',
        '--mount',f'type=bind,src={Path(__file__).resolve()},dst=/oracle.py,readonly',
        '--mount',f'type=bind,src={inputs.resolve()},dst=/inputs.jsonl,readonly',
        '--mount',f'type=bind,src={output},dst=/out','--entrypoint','/usr/bin/python3',IMAGE,
        '/oracle.py','--worker','--inputs','/inputs.jsonl','--output','/out']
    (output/'launch.json').write_text(json.dumps(command,indent=2)+'\n')
    try:
        with (output/'operation.log').open('x') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=140,check=True)
    finally:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    (worker if args.worker else run)(args.inputs,args.output)
