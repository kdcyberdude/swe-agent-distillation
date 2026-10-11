"""Timing only under earned native agreement; absolute FP32 accuracy stays held."""
import inspect
from pathlib import Path

old=__import__('baseline32k-small-sft-window-attention-screen-v1')
guards=__import__('baseline32k-small-sft-window-attention-worker-v1')
POLICY=dict(old.POLICY,timing_admission_scope='Earned same-input candidate/native agreement; absoluteFP32 remains held')
LIMITS=old.LIMITS
JOB=guards.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-window8166-AD102-v1'
EVIDENCE={str(JOB/n):digest for n,digest in (
    ('receipt.json','82c8694f04e0148afd90ea625a52199055565feda9e1c060da116da93961644e'),
    ('worker/local8166.result.json','6d5d901b6b3b1cd2fc9fef9bcbe09bb88150592c9a5648d97b2f3a0c10dbcd8e'),
    ('worker/summary.json','132b70dc331d49d338923ed4b9fd65c962c9ba8bee0be2bd3c08f2689d180db8'),
    ('worker/worker.result.json','17f2133930ab32a638d84b9f9151a1a4da96a40d1eb552857ef809a34d4dbf2d'))}
PAYLOAD_SHA='8273c4ecc42179f5fdb1f9f6936679aa594490d5a52b305fc9b01ed75a275c5a'


def earned():
    for path,digest in EVIDENCE.items():
        guards.require(Path(path).stat().st_size<=2**20 and guards.sha(path)==digest,'Exact actual closed screen evidence')
    receipt=guards.read(JOB/'receipt.json');summary=guards.read(JOB/'worker/summary.json')
    worker=guards.read(JOB/'worker/worker.result.json');value=guards.read(JOB/'worker/local8166.result.json')
    guards.require(receipt['finished_utc'] and receipt['exit_code']==0 and summary['passed'] and worker['passed']
        and worker['completed_cases'][0]['sha256']==EVIDENCE[str(JOB/'worker/local8166.result.json')]
        and value['fixture_payload_sha256']==PAYLOAD_SHA and value['historical_tokens']==8166
        and value['status']=='accuracy_held' and value['numerical_diagnostic_pass'] is False and value['timing'] is None
        and value['policy']==old.POLICY and set(value['candidate_native_deltas'])=={'Y','dQ','dK','dV'}
        and all(row['passed'] and row['finite'] for row in value['candidate_native_deltas'].values()),
        'Same represented input/source and earned native agreement; preserve absoluteFP32 hold')
    return value


source=inspect.getsource(old.run)
start=source.index('    # One independent FP32 reference and one run of each implementation.\n')
end=source.index('    result=dict(',start)
before=source[start:end]
after='''    prior=earned()
    comparisons=prior['comparisons_to_FP32']
    direct_delta=prior['candidate_native_deltas']
    accuracy=True  # Only the explicitly earned native-agreement timing ingress.
'''
edits=[(before,after),('numerical_diagnostic_pass=accuracy','numerical_diagnostic_pass=False'),
    ('operation_numerical_qualified=accuracy','operation_numerical_qualified=False'),
    ("        comparisons_to_FP32=comparisons,candidate_native_deltas=direct_delta,",
     "        comparisons_to_FP32=comparisons,candidate_native_deltas=direct_delta,\n        prior_accuracy_evidence=EVIDENCE,absolute_FP32_qualification_held=True,reference_or_accuracy_rerun=False,"),
    ("scope='Same8166 real represented inputs, native/window wholeFW+inputVJP including identical KV expansion; excludes load/reference/first-use. Not matching32K training.'",
     "scope='Same8166 native/window wholeFW+inputVJP paired timing under earned native agreement. No FP32/reference/accuracy rerun; absoluteFP32 held and no32K training qualification.'")]
# Each implementation receives one untimed first-use call, then at most3pairs.
timing_before='''        rows=[];stopped=False
        for pair,order in enumerate'''
timing_after='''        for family in (native,candidate):
            tensors,_=execute(family);del tensors
        rows=[];stopped=False
        for pair,order in enumerate'''
edits.append((timing_before,timing_after))
run=guards.private(old.run,edits,dict(old.run.__globals__,POLICY=POLICY,earned=earned,EVIDENCE=EVIDENCE))
