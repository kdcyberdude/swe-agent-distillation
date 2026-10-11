"""Timing-only immutable metadata successor; no actual qualification read."""
import copy
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
OLD=H/(P+'preparation-v1.json')
OLD_SHA='b58d6cc9adf3d4c297384e2fc355c11e03e9a7c007377c074e51e0d8210f2c65'
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def build():
    raw=OLD.read_bytes();assert hashlib.sha256(raw).hexdigest()==OLD_SHA
    prep=copy.deepcopy(json.loads(raw))
    for path in [OLD,H/(P+'proof-v1.json')]+[H/(P+s) for s in ('worker-v2.py','assemble-v2.py','prepare-v2.py','proof-v2.py','guide-v2.md')]:
        prep['source_sha256'][str(path)]=pin(path)['sha256']
    prep.update(schema='e2b_native_M2_passive_timing_source_preparation_v2',source_count=len(prep['source_sha256']),
        timing_contract=dict(schema='e2b_native_pair_host_API_interval_v1',clock='time.monotonic_ns',
            pair='Min of two POST starts to max of two POST returns; startup/reset/tokenize/arm/take/cleanup excluded',
            serial='Envelope = sum request wall intervals + within-pair host gap; no asserted exact equality',
            concurrent='Envelope; sum, union, overlap reported separately; no GPU-time claim',
            actual_tokens='Separate original native terminal counts; diagnostic contractions excluded from useful work'))
    prep['root_assembly_template']['entry']=str(H/(P+'assemble-v2.py'))
    prep['root_assembly_template']['outputs_by_schedule']={schedule:{name:str(H/('e2b-grpo-native-M2-passive-'+schedule+'-root-resume-20261011-'+name+'-v2.json')) for name in ('packet','authority','plan','manifest','result')} for schedule in ('serial','concurrent')}
    prep['root_assembly_template']['job_label_by_schedule']={schedule:'e2b_grpo_original_K6_passive_native_'+schedule+'_timing_resume_20261011_gpu0_v2' for schedule in ('serial','concurrent')}
    prep['queue_proposal']['command'][1]=str(H/(P+'worker-v2.py'))
    prep['queue_proposal']['label']='<exact root_assembly_template.job_label_by_schedule entry>'
    prep['measurement_scope']='Host POST pair interval and both request intervals, native compact tokens/q after quiescence; all residual HTTP/resource/host observation overhead included; no startup or GPU-time inference'
    return prep
if __name__=='__main__':
    with (H/(P+'preparation-v2.json')).open('x') as stream:json.dump(build(),stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
