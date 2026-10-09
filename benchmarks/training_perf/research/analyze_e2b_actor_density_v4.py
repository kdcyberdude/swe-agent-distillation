"""Stdlib-only retained actor/native diagnostic readout; never loads a model."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)


def analyze(job):
    manifest=json.loads((job/'job.json').read_text());receipt=json.loads((job/'receipt.json').read_text())
    worker=job/'worker';record=json.loads((worker/'density-diagnostic.json').read_text())
    for digest in set(manifest['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Archived source hash differs')
    path=HERE/'e2b_actor_density_v1.py';digest=manifest['source_sha256'][str(path)]
    require(sha(path)==digest,'Immutable original HTTP/mask helper changed')
    spec=importlib.util.spec_from_file_location('_readout_original_http',path)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    sampled={};raw_hashes={}
    for path in sorted(worker.glob('*-sample.json')):
        raw=json.loads(path.read_text());require(hashlib.sha256(raw['response_utf8'].encode()).hexdigest()==raw['response_sha256'],'Raw HTTP hash differs')
        parsed=original.parse_response(raw['request'],json.loads(raw['response_utf8']))
        sampled[path.stem.removesuffix('-sample')]=(raw['request'],parsed)
        raw_hashes[str(path)]=sha(path)
    witnesses=record.get('distribution_witnesses',[]);resident=record.get('resident_witnesses',[])
    for item in witnesses:
        key=item['mode']+'-'+item['case'];body,parsed=sampled[key];witness=item['witness'];steps=witness['steps']
        require(witness['all_passed'] and [s['sampled_token_id'] for s in steps]==parsed['generated_token_ids'], 'Sampler/natural terminal differs')
        prompt_sha=hashlib.sha256(json.dumps(body['prompt'],separators=(',',':')).encode()).hexdigest()
        require(len(steps)==len(parsed['raw_generated_logprobs']) and all(
            s['passed'] and s['full_vocab_logits_byte_equal'] and s['requested_and_effective_neutral'] and
            s['raw_FP32_logits_sha256']==s['actual_TopKTopP_input_sha256'] and
            s['density_basis']=='e2b_observed_neutral_distribution_v2' and s['action_index']==i and
            s['actual_sampling_seed']==body['seed'] and s['prompt_ids_sha256']==prompt_sha and
            abs(s['sampling_logprob']-parsed['raw_generated_logprobs'][i])<=1e-6
            for i,s in enumerate(steps)), 'Actual sampled distribution proof differs')
        require(all(s['actual_penalty_branch']['called'] and s['actual_penalty_branch']['no_penalties'] and s['actual_penalty_branch']['returned_same_tensor'] and s['actual_penalty_branch']['before_sha256']==s['actual_penalty_branch']['after_sha256'] and not any(v['used_by_penalty_branch'] for v in s['raw_penalty_metadata'].values()) for s in steps),'Actual inactive penalty bypass proof differs')
        captured=json.loads((worker/(key+'-sampler.json')).read_text())
        require(hashlib.sha256(captured['response_utf8'].encode()).hexdigest()==captured['response_sha256'] and
            json.loads(captured['response_utf8'])['results']==[witness], 'Original sampler RPC payload differs')
    for witness in resident:
        require(witness['actual_adapter_bytes_loaded'] and witness['actual_nonzero_B_bytes_loaded'] and
            witness['adapter_projection_count']==50 and witness['B_scaling']==2 and witness['unused_slices_and_padding_zero'], 'Resident100-tensor proof differs')
    rows=record.get('native',{}).get('rows',[]);checks=[]
    for row in rows:
        for name in ('actor_generated_vs_native','actor_prompt_vs_native'):
            value=row[name];actual=original.comparisons(value['actor_raw_logprobs'],value['native_teacher_forced_logprobs'])
            require(actual==value, 'Recorded density errors differ from retained scores')
        require(row['passed']==all(row[k]['passed'] for k in ('actor_generated_vs_native','actor_prompt_vs_native')), 'Density gate differs')
        checks.append({'mode':row['mode'],'case':row['case'],'passed':row['passed'],
            'generated_mean':row['actor_generated_vs_native']['mean_abs_logprob_error'],
            'generated_max':row['actor_generated_vs_native']['max_abs_logprob_error'],
            'prompt_mean':row['actor_prompt_vs_native']['mean_abs_logprob_error'],
            'prompt_max':row['actor_prompt_vs_native']['max_abs_logprob_error']})
    ended=record.get('final_resource_snapshot',{}).get('gpus',{})
    owned={p['pid'] for p in record.get('stopped_owned_processes',[])}
    cleanup=all(not any(o['pid'] in owned for o in ended.get(str(gpu),{}).get('owners',[])) for gpu in (0,2))
    complete=len(sampled)==len(witnesses)==len(rows)==4 and len(resident)==2
    if record['status']=='density_pilot_pass':require(complete and all(r['passed'] for r in checks) and cleanup,'Incomplete success claim')
    log=(worker/'actor.log').read_text(errors='replace')
    causes=list(dict.fromkeys(re.findall(r'(?:AttributeError|ValueError|RuntimeError):[^\r\n]+',log)))
    return {'kind':'e2b_actual_actor_density_CPU_readout_v4','job':str(job),'status':record['status'],
        'thresholds':{'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10},
        'matched_native_rows_completed':len(rows),'HTTP_samples_completed':len(sampled),'distribution_witnesses_completed':len(witnesses),
        'resident_witnesses_completed':len(resident),'expected_native_rows':4,'density_checks':checks,
        'runtime_witness_complete':complete,'cleanup_owned_PIDs_absent_final_GPU_snapshot':cleanup,
        'runtime_failure':record.get('error'),'actor_error_causes':causes,
        'queue_receipt':receipt,'actor_ready_seconds':record.get('actor_ready_seconds'),'controller_wall_seconds':record['wall_seconds'],
        'peak_resources':record['peak_resources'],'raw_HTTP_file_sha256':raw_hashes,
        'sources':{'manifest':sha(job/'job.json'),'receipt':sha(job/'receipt.json'),'controller_result':sha(worker/'density-diagnostic.json'),
            'actor_log':sha(worker/'actor.log'),'analyzer':sha(__file__)},
        'legacy_contract_changed':False,'quality_or_GRPO_cycle_measured':False,
        'scope':'Only earned complete sampled density/resident evidence listed; absent native rows are unmeasured. No task reward, training, K6, convergence or capacity claim.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('job',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=analyze(args.job.resolve())
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({k:result[k] for k in ('status','matched_native_rows_completed','distribution_witnesses_completed')}))


if __name__=='__main__':main()
