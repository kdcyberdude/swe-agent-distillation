"""Stdlib-only readout of immutable HTTP capture plus native continuation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import types

ROOT=Path(__file__).resolve().parents[3]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def load(path):return json.loads(path.read_text())


def readout(capture,continuation):
    oldjob,job=load(capture/'job.json'),load(continuation/'job.json')
    for directory,manifest in [(capture,oldjob),(continuation,job)]:
        for original,digest in manifest['source_sha256'].items():
            assert sha(directory/'sources'/digest)==digest,'Archived source hash changed: '+original
        assert load(directory/'launch.json')['job_sha256']==sha(directory/'job.json')
    path=ROOT/'benchmarks/training_perf/research/e2b_actor_density_v1.py'
    contract=types.ModuleType('_retained_density_contract');contract.__file__=str(path)
    exec(compile((capture/'sources'/oldjob['source_sha256'][str(path)]).read_bytes(),str(path),'exec'),contract.__dict__)
    cases=load(capture/'worker/actual-cases.json');native=load(continuation/'worker/native-continuation.json')
    assert native['thresholds']=={'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10}
    rows=[]
    for case in cases:
        sample=load(capture/f'worker/{case["mode"]}-{case["case"]}-sample.json')
        echo=load(capture/f'worker/{case["mode"]}-{case["case"]}-prompt.json')
        for raw in (sample,echo):assert hashlib.sha256(raw['response_utf8'].encode()).hexdigest()==raw['response_sha256']
        sampled=contract.parse_response(sample['request'],json.loads(sample['response_utf8']))
        prompted=contract.parse_response(echo['request'],json.loads(echo['response_utf8']))
        prefix=len(sample['request']['prompt']);ids=sample['request']['prompt']+sampled['generated_token_ids']
        assert case['segment']['input_ids']==ids and case['segment']['action_mask']==[False]*prefix+[True]*len(sampled['generated_token_ids'])
        assert case['actor_generated_logprobs']==sampled['raw_generated_logprobs']
        assert case['actor_prompt_logprobs']==prompted['raw_prompt_logprobs'][prefix:]
        assert case['segment']['old_logprobs']==[None]*prefix+case['actor_generated_logprobs']
        measured=next((r for r in native['rows'] if (r['mode'],r['case'])==(case['mode'],case['case'])),None)
        row={'mode':case['mode'],'case':case['case'],'prompt_tokens':prefix,'returned_actions':len(sampled['generated_token_ids']),
            'native_scored':measured is not None,'HTTP_transport_and_mask_verified':True,
            'actor_decode_vs_prompt':contract.comparisons(case['actor_generated_logprobs'],case['actor_prompt_logprobs'])}
        if measured is not None:
            row['native_comparisons']={}
            for name,actor in [('actor_generated_vs_native',case['actor_generated_logprobs']),('actor_prompt_vs_native',case['actor_prompt_logprobs'])]:
                expected=contract.comparisons(actor,measured[name]['native_teacher_forced_logprobs']);assert expected==measured[name]
                row['native_comparisons'][name]=expected
            details=[]
            for index,(decode,prompt,current) in enumerate(zip(case['actor_generated_logprobs'],case['actor_prompt_logprobs'],measured['actor_generated_vs_native']['native_teacher_forced_logprobs'])):
                details.append({'action_index':index,'absolute_token_position':prefix+index,'preceding_hidden_row':prefix+index-1,
                    'target_token_id':sampled['generated_token_ids'][index],'HTTP_decode':decode,'HTTP_prompt':prompt,'native_teacher_forced':current,
                    'abs_decode_native':abs(decode-current),'abs_prompt_native':abs(prompt-current),'abs_decode_prompt':abs(decode-prompt),
                    'native_over_behavior_probability_ratio':math.exp(current-decode),'exceeds_max_gate':max(abs(decode-current),abs(prompt-current))>.10})
            row['all_action_details']=details;row['largest_difference']=max(details,key=lambda r:max(r['abs_decode_native'],r['abs_prompt_native']))
        rows.append(row)
    receipts=[load(directory/'receipt.json') for directory in (capture,continuation)]
    return {'kind':'e2b_actor_native_density_readout_v2','status':native['status'],'thresholds':native['thresholds'],
        'rows':rows,'HTTP_cases':len(rows),'native_scored_cases':len(native['rows']),'unscored_cases':len(rows)-len(native['rows']),
        'original_failure':'Native constructor device_map required unavailable accelerate; original capture and failure retained',
        'composite_queue_wall_seconds':sum(r['wall_seconds'] for r in receipts),'receipts':receipts,
        'original_actor_peak_resources':load(capture/'worker/density-diagnostic.json')['peak_resources'],
        'native_peak_reserved_bytes':native['peak_reserved_bytes'],'resident_byte_witness':False,'effective_sampler_witness':False,
        'file_sha256':{str(p):sha(p) for p in [capture/'worker/actual-cases.json',capture/'worker/density-diagnostic.json',continuation/'worker/native-continuation.json',Path(__file__)]},
        'interpretation':'First scored base/ordinary case exceeded the unchanged maximum .10 gate. Other three native cases were unscored after early stop. HTTP decode/prompt differences and native/prompt differences are separate observations; causes unproven. No training/rollout/quality/32k admission.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--capture',type=Path,required=True);parser.add_argument('--continuation',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=readout(args.capture,args.continuation)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'native_scored_cases':result['native_scored_cases'],'unscored_cases':result['unscored_cases'],'output':str(args.output)}))
