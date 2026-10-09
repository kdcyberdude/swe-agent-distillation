"""NEW provisional actual-q parent using the immutable original bounded lifecycle.

Actor remains resident during learner update, as in V4; fresh actor reload then
fresh Adam/RNG restore retain the original order. No HTTP/Docker/GPU at import.
Original on-policy failures stay diagnostic; no quality promotion is implied.
"""
from pathlib import Path
import re
from types import SimpleNamespace

import e2b_offpolicy_learner_v1 as learner
from e2b_offpolicy_admission_v1 import ARITHMETIC,PROTOCOL,load,pinned,preflight
from e2b_public_episode_v1 import require,sha

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'e2b_full_cycle_parent_v4.py'
SOURCE_SHA='ca47fb1b72e7bc679a43cac167fa4fcf84e94bd44957c1be807a7f0691b9e3b9'
LEARNER=HERE/'e2b_offpolicy_learner_v1.py'


def original_actor_packet(report):
    job=Path(report['raw_capture_proof']['job'])
    manifest=pinned({'path':str(job/'job.json'),'sha256':report['evidence_sha256'][str(job/'job.json')]})
    receipt=pinned({'path':str(job/'receipt.json'),'sha256':report['raw_capture_proof']['receipt_sha256']})
    command=receipt['command'];path=command[command.index('--packet')+1];digest=manifest['source_sha256'][path]
    original=pinned({'path':str(job/'sources'/digest),'sha256':digest})
    return original['original_packet']


def admission(packet,namespace):
    report=preflight(packet,{'actor_identity':packet['identity'],'cycle_id':packet['cycle_id'],'rollouts':[]})
    tested=original_actor_packet(report);namespace['owner'].packet_gate(tested)
    require(packet['gpus']==[0,2] and packet['server_cores']==list(range(8))
        and packet['learner_cores']==list(range(8,12)) and packet['collector_cores']==[12,13]
        and packet['task_id']=='fastapi_14301' and packet['episode_timeout_seconds']==120
        and packet['update_timeout_seconds']==packet['restore_timeout_seconds']==120
        and packet['parent_timeout_seconds']==1200,'Original GPU/CPU/TRAIN#5/task/phase bounds changed')
    require(len(packet['seeds'])==6 and len(set(packet['seeds']))==6
        and all(type(seed) is int for seed in packet['seeds'])
        and re.fullmatch(r'[A-Za-z0-9_-]+',packet['cycle_id']),'Six distinct fresh K6 seeds/cycle required')
    adapter=packet['initial_adapter']
    require(Path(adapter['path'])==Path(adapter['directory'])/'adapter_model.safetensors'
        and sha(adapter['path'])==packet['identity']['adapter_sha256']==report['adapter_sha256']
        ==tested['adapter']['export']['safetensors_file_sha256']
        and packet['identity']['actor_alias']==tested['adapter']['alias'],
        'Exact original nonzero acting adapter bytes/alias required')
    overrides=list(tested['actor_overrides'])
    overrides[overrides.index('--worker-extension-cls')+1]='e2b_cycle_runtime_witness_v1.CycleWitness'
    require(packet['actor']==tested['actor'] and packet['actor_overrides']==overrides
        and packet['actor_extra_environment']==tested['actor_extra_environment'],
        'Tested actual actor renderer/math/environment changed')
    expected=[str(namespace['PYTHON']),str(namespace['ENTRY']),*packet['actor']['argv'][1:],
        *packet['actor_overrides'],'--lora-modules',packet['identity']['actor_alias']+'='+adapter['directory']]
    require(report['actor_recipe']['argv']==expected
        and report['actor_recipe']['math_overrides']==packet['actor_overrides']
        and packet['actor_overrides'][packet['actor_overrides'].index('--worker-extension-cls')+1]
            =='e2b_cycle_runtime_witness_v1.CycleWitness','Actual tested actor invocation differs')
    namespace['head_gate'](report['realized_FP32_head'],packet['source_sha256'])
    mandatory=(Path(__file__).resolve(),SOURCE,HERE/'e2b_full_cycle_parent_v3.py',LEARNER,
        namespace['ENTRY'],namespace['COLLECTOR'],HERE/'e2b_public_episode_worker_v1.py',
        HERE/'e2b_public_episode_v1.py',HERE/'e2b_actor_density_v1.py',HERE/'e2b_chat_capture_v1.py',
        HERE/'e2b_chat_sampler_witness_v1.py',HERE/'e2b_cycle_runtime_witness_v1.py',
        HERE/'e2b_owner_snapshot_v1.py',HERE/'e2b_owner_snapshot_v2.py',namespace['ENERGY'])
    require(all(packet['source_sha256'].get(str(path))==sha(path) for path in mandatory),
        'Complete unchanged parent/lifecycle/observer/source fingerprints required')
    return report


def collector_run(packet,attempt,output):
    # V2 already reuses the original public task/reset/grader/capture source.
    # Change only its private learner/core bindings for this distinct protocol.
    from e2b_public_episode_worker_v2 import prepared as original_collector
    original=original_collector();original.core,original.preflight=learner.core,preflight
    return original.run(packet,attempt,output)


def parent_write(path,result):
    result={**result,'schema':'e2b_prospective_offpolicy_parent_v1','optimization_protocol':PROTOCOL,
        'arithmetic_mode':ARITHMETIC,'original_onpolicy_correspondence_gate_enforced':False,
        'original_saved_two_chat_correspondence_status':'FAILED_UNCHANGED',
        'training_quality_qualified':False,'whole_model_backward_qualified_before_this_cycle':False,
        'lifecycle_order':'original: actor resident during learner update/export; fresh actor reload then fresh Adam/RNG restore'}
    learner.prepared_write(path,result)


def lifecycle_source():
    require(sha(SOURCE)==SOURCE_SHA,'Immutable V4 parent changed')
    code=load(SOURCE,'_e2b_offpolicy_v4_source').lifecycle_source()
    replacements=(("'e2b_full_cycle_parent_v4'","'e2b_prospective_offpolicy_parent_v1'",1),
        ('from e2b_public_episode_worker_v2 import run','run = _offpolicy_collect',1),
        ("owner.write(self.output/'full-cycle-parent.json', result)",
            "_offpolicy_parent_write(self.output/'full-cycle-parent.json', result)",1))
    for before,after,count in replacements:
        require(code.count(before)==count,'Original private parent seam changed: '+before);code=code.replace(before,after)
    return code


def prepared():
    namespace={'__name__':'_e2b_offpolicy_parent_lifecycle','__file__':str(Path(__file__).resolve()),
        '_offpolicy_collect':collector_run,'_offpolicy_parent_write':parent_write}
    exec(compile(lifecycle_source(),str(SOURCE)+':explicit-offpolicy-bindings','exec'),namespace)
    namespace.update(learner=learner,LEARNER=LEARNER)
    namespace['admission']=lambda packet:admission(packet,namespace)
    return SimpleNamespace(**namespace)


if __name__=='__main__':prepared().main()
