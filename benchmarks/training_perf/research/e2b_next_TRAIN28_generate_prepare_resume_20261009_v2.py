"""Freeze reset-bound original TRAIN28 facades and a held original recipe packet."""
from datetime import datetime, timezone
import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def read(path):return json.loads(Path(path).read_text())
def require(ok,message):
    if not ok:raise ValueError(message)


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def main():
    start=time.monotonic();signal.alarm(150)
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45/empty CUDA required')
    reset_path=HERE/'e2b-next-TRAIN28-snapshot-reset-evidence-resume-20261009-v1.json';reset=read(reset_path)
    receipt_path=HERE/'e2b-next-TRAIN28-root-reset-runner-receipt-resume-20261009-v1.json';receipt=read(receipt_path)
    prespec=HERE/'e2b-next-TRAIN28-independent-selection-resume-20261009-prespec-v1.json';spec=read(prespec)
    require(reset['status']=='EXACT_UPSTREAM_TREE_FRESH_RESET_PASS' and reset['task_number']==28 and reset['task_id']=='fastapi_13537'
        and reset['temporary_removed_after_exit'] is True and receipt['exit_code']==0 and receipt['resource_violation'] is None
        and receipt['reset_result']==ref(reset_path) and receipt['CPU45_allocation_released'],'Actual fresh reset C0 required')
    oldprep_path=HERE/'e2b-next-TRAIN27-resume-20261009-preparation-v3.json';oldprep=read(oldprep_path)
    prior_AP=read(HERE/'e2b-next-TRAIN27-resume-20261009-admitted-plan-v3.json')
    prior_CPU=read(HERE/'e2b-next-TRAIN27-readout-admitted-plan-resume-20261009-v2.json')
    require(spec['previous_complete_original_group']==ref(HERE/'e2b-next-TRAIN27-readout-resume-20261009-result-v3.json'),'Independent original preceding group changed')
    deltas=[];paths=[]
    kinds=[('group',1),('episode',1),('collector',1),('image_alias',1),('readout',1),('source_overlay_admission',1),('readout',2),('readout_bind',2)]
    for kind,version in kinds:
        old=HERE/f'e2b_next_TRAIN27_{kind}_resume_20261009_v{version}.py';before=old.read_text()
        allowed={**prior_AP['source_sha256'],**prior_CPU['source_sha256']}
        require(sha(old)==allowed[str(old)],'Prior qualified actual facade pin differs')
        pairs=[('TRAIN27','TRAIN28'),('task27','task28'),('fastapi_14306','fastapi_13537'),('FASTAPI14306','FASTAPI13537'),
            ("spec['task_number'] == 27","spec['task_number'] == 28"),("'task_number':27","'task_number':28"),('canonical[26]','canonical[27]')]
        literals={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(before).body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Constant)}
        values=dict(PRESPEC_SHA=sha(prespec),RESET_SHA=sha(reset_path),SNAPSHOT_SHA=reset['snapshot']['sha256']) if kind=='group' else dict(UPSTREAM_SHA=reset['primary_upstream']['sha256'],BASE=reset['reset']['base_commit'],HEAD=reset['reset']['snapshot_head'],TREE=reset['reset']['snapshot_tree'],SNAPSHOT_SHA=reset['snapshot']['sha256']) if kind=='episode' else dict(ORIGINAL_SHA=sha(HERE/'e2b_next_TRAIN28_readout_resume_20261009_v1.py')) if kind=='readout' and version==2 else {}
        pairs.extend((literals[k],v) for k,v in values.items())
        pairs.extend([(f'e2b-next-TRAIN28-resume-20261009-preparation-v3.json','e2b-next-TRAIN28-resume-20261009-preparation-v1.json'),
            ('e2b-next-TRAIN28-readout-resume-20261009-preparation-v3.json','e2b-next-TRAIN28-readout-resume-20261009-preparation-v1.json')])
        after=before
        for a,b in pairs:after=after.replace(a,b)
        inverse=after
        for a,b in reversed(pairs):inverse=inverse.replace(b,a)
        require(inverse==before,'Complete metadata-only source inverse differs: '+kind+str(version));ast.parse(after)
        new=HERE/f'e2b_next_TRAIN28_{kind}_resume_20261009_v{version}.py'
        if new.exists():require(new.read_text()==after,'Retained exact first-preparer facade differs')
        else:
            with new.open('x') as stream:stream.write(after)
        paths.append(new);deltas.append(dict(kind=kind,version=version,old=ref(old),new=ref(new),metadata_bindings=pairs,inverse_exact=True))
    group=importlib.import_module('e2b_next_TRAIN28_group_resume_20261009_v1')
    worker=importlib.import_module('e2b_next_TRAIN28_collector_resume_20261009_v1')
    reader=importlib.import_module('e2b_next_TRAIN28_readout_resume_20261009_v2')
    overlay=importlib.import_module('e2b_next_TRAIN28_source_overlay_admission_resume_20261009_v1')
    sources={**prior_AP['source_sha256'],**{str(p):sha(p) for p in paths+[prespec,reset_path,receipt_path,Path(__file__),oldprep_path]}}
    sources.update(spec['sources']);sources[reset['snapshot']['path']]=reset['snapshot']['sha256'];sources[reset['primary_upstream']['path']]=reset['primary_upstream']['sha256']
    for name in ('e2b-next-TRAIN28-reset-resume-20261009-preparation-v1.json','e2b-next-TRAIN28-selection-reset-source-proof-resume-20261009-v1.json','e2b-next-TRAIN28-root-reset-runner-source-proof-resume-20261009-v1.json','root_train28_reset_runner_resume_20261009_v1.py','e2b-next-TRAIN28-upstream-fetch-receipt-resume-20261009-v1.json'):
        p=HERE/name;sources[str(p)]=sha(p)
    prep=copy.deepcopy(oldprep);packet=copy.deepcopy(oldprep['packet'])
    packet.update(task_id=group.TASK,cycle_id='E2BTRAIN28_FASTAPI13537_OCT09_GROUP0',source_sha256=sources)
    packet['identity']['snapshot_sha256']=group.SNAPSHOT_SHA
    packet['Docker_image_alias_contract']=worker.image.CONTRACT
    prep['Docker_image_alias_contract']=worker.image.CONTRACT
    prep.update(schema='e2b_next_TRAIN28_resident_K6_preparation_v1',default_off=True,dispatch_admitted=False,selected_task=dict(task_number=28,instance_id=group.TASK),
        worker=str(Path(worker.__file__)),worker_sha256=sha(worker.__file__),prospective_reader=ref(reader.__file__),source_sha256=sources,packet=packet,
        prespec=ref(prespec),snapshot_reset_evidence=ref(reset_path),previous_complete_original_group=spec['previous_complete_original_group'],
        decision='Collect independent canonical TRAIN28 fastapi_13537 under original same-policy K6 collector, summary, image, q and strict grading. No learner update or complete-cycle performance is presumed.',
        hold_reason='HELD for root source/owner/resource admission; actual fresh reset C0 is earned, runtime facades are frozen. Combined largeGRPO + this collector is26CPU/208GiB; first wait for GPU1 capture closure if its resources remain allocated.')
    checks=[]
    def check(name,ok):require(ok,name);checks.append(name)
    def reject(name,fn):
        try:fn()
        except ValueError:checks.append(name);return
        raise ValueError('Missing negative rejection: '+name)
    group.task_gate(packet);checks.append('actual_canonical28_prespec_reset_snapshot_original_K6_gate')
    reject('wrongtask_rejected',lambda:group.task_gate({**packet,'task_id':'fastapi_14306'}))
    reject('wrongseeds_rejected',lambda:group.task_gate({**packet,'seeds':[1,2,3,4,5,6]}))
    reject('changed8192learnerguard_rejected',lambda:group.task_gate({**packet,'learner_sequence_max':32768}))
    worker.summary_protocol_gate(prep,packet);checks.append('original_qualified_summary_image_sources_pinned')
    check('original_initial_policy_q_graph_seeds_limits_unchanged',all(packet[k]==oldprep['packet'][k] for k in ('actor','actor_overrides','actor_extra_environment','rollout_budget','chat_capture_policy','seeds','learner_sequence_max','initial_adapter')))
    body,seams=worker.module_source();runtime=worker.prepared();strict=reader.prepared();changed,original=overlay.admission_source()
    check('complete_original_collector_and_strict_source_overlay_inverse',len(seams)==9 and changed.replace(overlay.AFTER,overlay.BEFORE)==original and strict.assess.__globals__['admitted'] is overlay.admitted)
    executed=copy.deepcopy(prep);executed['source_sha256']={**sources,'ROOT_SYNTHETIC_METADATA_ONLY':'abc'};executed['packet']['source_sha256']=executed['source_sha256']
    check('strict_root_source_overlay_accepts_exact_packet_inventory',overlay.packet_source_overlay(executed,prep))
    bad=copy.deepcopy(executed);bad['packet']['episode_timeout_seconds']=121
    check('strict_root_source_overlay_rejects_changed_episode',not overlay.packet_source_overlay(bad,prep))
    check('canonical_task28_outer',read(ROOT/'benchmarks/task_ids.json')[27]==prep['selected_task']['instance_id'])
    proof=HERE/'e2b-next-TRAIN28-runtime-source-proof-resume-20261009-v1.json'
    write(proof,dict(status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),checks=checks,checks_passed=len(checks),actual_reset=ref(reset_path),actual_root_receipt=ref(receipt_path),
        qualified_source_facade_inverses=deltas,synthetic_checks_not_episodes_or_rewards=True,selected_outcomes_read=False,source_pin_qualification_only=True,
        prior_large_source_pins_rehashed=False,GPU_Docker_HTTP_framework_calls=0,CPU=dict(affinity=[45],math_threads=1,seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    sources[str(proof)]=sha(proof);prep['CPU_source_proof']=ref(proof)
    pfile=HERE/'e2b-next-TRAIN28-resume-20261009-preparation-v1.json';write(pfile,prep)
    manifest=read(HERE/'e2b-next-TRAIN27-resume-20261009-manifest-preparation-v3.json')
    manifest.update(label='e2b_next_TRAIN28_K6_collectors_resume_20261009_gpu0_v1',default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],decision=prep['decision'],source_sha256={**sources,str(pfile):sha(pfile)},
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(HERE/'e2b-next-TRAIN28-resume-20261009-admitted-plan-v1.json'),'--output','{output}','--run'])
    module_spec=importlib.util.spec_from_file_location('_TRAIN28_queue_schema',HERE.parent/'gpu_queue.py');queue=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(queue)
    queue.validate(manifest,verify_sources=False)
    mfile=HERE/'e2b-next-TRAIN28-resume-20261009-manifest-preparation-v1.json';write(mfile,manifest)
    cpu=read(HERE/'e2b-next-TRAIN27-readout-resume-20261009-preparation-v3.json')
    cpu.update(reader=str(Path(reader.__file__)),reader_sha256=sha(reader.__file__),CPU_source_proof=ref(proof),prespec=ref(prespec),source_sha256={**sources,str(pfile):sha(pfile)},expected_job_label=manifest['label'],operation=None,
        proposed_CPU_output=str(HERE/'e2b-next-TRAIN28-readout-resume-20261009-result-v1.json'),decision=prep['decision'],hold_reason='HELD actual GPU terminal operation binding and root CPU source admission; strict current packet source overlay preserved.')
    cfile=HERE/'e2b-next-TRAIN28-readout-resume-20261009-preparation-v1.json';write(cfile,cpu)
    signal.alarm(0);print(json.dumps(dict(status='FROZEN_HELD_ORIGINAL_TRAIN28',preparation=ref(pfile),manifest=ref(mfile),CPU_preparation=ref(cfile),source_proof=ref(proof))))


if __name__=='__main__':main()
