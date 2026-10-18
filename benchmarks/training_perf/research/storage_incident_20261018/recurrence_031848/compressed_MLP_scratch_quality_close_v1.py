import argparse,hashlib,json,math
from pathlib import Path
from types import ModuleType
OUT=Path('/alex/gemma_swe_artifacts/small_sft70_20261016')
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
JOBS=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(7,11),required=True);seed=p.parse_args().seed

def read(path):return json.loads(Path(path).read_text())
def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(2**20):result.update(block)
    return result.hexdigest()

label=f'small-sft70-compressed-MLP-scratch-seed{seed}-quality17-20261018-v1';job=JOBS/label
manifest=read(job/'job.json');receipt=read(job/'receipt.json')
assert receipt['exit_code']==0 and not receipt['timed_out']
for digest in set(manifest['source_sha256'].values()):assert sha(job/'sources'/digest)==digest
score=read(job/'worker/quality.json');paired=score['paired_repository_uncertainty']
assert score['schema']=='sft_mfu_20261013_common_native_quality_v1'
assert score['fixture_sha256']=='0a1e3ca8ed0cf056c3a24fa1baeef7e36025ffb4c15977f548f969da6a47cd49'
assert not score['protected129task_evaluation_used'] and not score['training_timing_includes_this_evaluation']
assert score['attention']=='original HF SDPA for every endpoint'
training=read(OUT/f'compressed_MLP_scratch_seed{seed}_matched17_closed_v1.json');assert training['passed'] and training['seed']==seed
assert score['scores']['initial']['adapter_sha256']==training['initial_adapter_sha256']
assert score['scores']['initial']['provenance']==dict(seed=seed,optimizer_step=0)
assert manifest['command'][manifest['command'].index('--candidate-job')+1]==f'small-sft70-compressed-MLP-scratch-seed{seed}-candidate17-20261018-v1'
assert manifest['command'][manifest['command'].index('--seed')+1]==str(seed)
control,candidate=[score['scores'][paired[k]] for k in ('native_label','candidate_label')]
for endpoint in (control,candidate):
    values=endpoint['score'];prov=endpoint['provenance']
    assert values['real_examples']==44 and len(values['per_repo'])==23 and values['target_tokens']==2850 and values['padding_forward_calls']==0
    assert math.isfinite(values['nll']) and values['nll']>=0 and prov['optimizer_step']==17
    assert sha(prov['state'])==prov['state_sha256'] and sha(Path(prov['state']).with_suffix('.json'))==prov['metadata_sha256']
expected=OUT/f'compressed-MLP-scratch-seed{seed}-candidate17-v1/rank2.training-state.safetensors'
assert Path(candidate['provenance']['state']).resolve()==expected.resolve()
statistics_path=str(ROOT/'benchmarks/training_perf/research/analyze_sft_quality_pair_v1.py')
archived=job/'sources'/manifest['source_sha256'][statistics_path]
module=ModuleType('archived_quality_statistics');module.__file__=statistics_path
exec(compile(archived.read_text(),statistics_path,'exec'),module.__dict__)
recomputed=module.bootstrap(control['score']['per_repo'],candidate['score']['per_repo'])
assert all(paired[k]==v for k,v in recomputed.items())
assert paired['draws']==10000 and paired['clusters']==23 and paired['margin_nats_per_token']==.01
passed=paired['upper95_nats_per_token']<=.01
assert paired['pilot_noninferiority_pass']==passed
report=dict(passed=passed,seed=seed,upper95_delta_NLL=paired['upper95_nats_per_token'],observed_delta_NLL=paired['observed_NLL_delta'],native_NLL=control['score']['nll'],candidate_NLL=candidate['score']['nll'],source_archives_verified=len(manifest['source_sha256']),initial_adapter_sha256=training['initial_adapter_sha256'],candidate_state_sha256=candidate['provenance']['state_sha256'],control_state_sha256=control['provenance']['state_sha256'],evidence_sha256={str(job/name):sha(job/name) for name in ('job.json','receipt.json','worker/quality.json')},scope='Original external44example/23repo/2850target matched17 teacher-forced NLL. Unchanged10000repo-bootstrap draws and.01nats/token upper95margin, recomputedfromarchivedstatisticssource. Protected129excluded; no repair/convergence, wholejobtime-energy or sustainedMFUclaim.')
with (OUT/f'compressed_MLP_scratch_seed{seed}_quality_closed_v1.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('passed','seed','upper95_delta_NLL','observed_delta_NLL','native_NLL','candidate_NLL')}))
