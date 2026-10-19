"""Derive unchanged accounting, corrected cohort paths and six M32 source guards."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    policies="""assert len(policies)==6 and len({p['pid'] for p in policies})==6
    prepared_spec=read(prep/'run_spec.json')
    for policy in policies:
        assert policy['default_enabled'] and policy['query_tile']==32 and policy['num_warps']==4
        assert policy['global_head_size']==512 and policy['query_heads']==8 and policy['KV_heads']==1
        assert policy['block_size']==16 and policy['min_query_length']==64
        assert policy['local_window']==[511,0] and policy['local_3D_threshold']==0
        assert policy['helper_sha256']==prepared_spec['prepared_sources_sha256']['inference_adk_qat_prefill_reuse.py']
        assert policy['source_sha256']==prepared_spec['prepared_sources_sha256']['inference_adk_qat_prefill_worker.py']
        assert policy['config_sha256']==prepared_spec['checkpoint_files']['config.json']['sha256']
        assert policy['backend_sha256']=='1057663d110e1d5229495a799027b27277c1eca325d5b6780fa2259afbf58a1a'"""
    plans=[('retain_and_audit_v292.py','retain_and_audit_v313.py',[
        ("version, kind = '291', 'mtp4_mem95_uni'","version, kind = '312', 'mtp4_M32_mem95_state15'"),
        ("'mtp4_mem95_uni_w480_m120_v291'","'mtp4_M32_mem95_state15_v312'"),
        ('retain_and_audit_v293.py','retain_and_audit_v314.py'),
        ("RECORD=BASE/'runs_mtp4_uni_v281'","RECORD=BASE/'runs_mtp4_M32_mem95_state15_v312'"),
        ('assert policies == []',policies),
    ]),('retain_and_audit_v293.py','retain_and_audit_v314.py',[
        ('V291 MTP4 ledger','V312 joint MTP4/M32 ledger'),
        ("'mtp4_mem95_uni_w480_m120_v291'","'mtp4_M32_mem95_state15_v312'"),
        ("'runs_mtp4_mem95_uni_v291'","'runs_mtp4_M32_mem95_state15_v312'"),
        ("'per_gpu_work_v293.json'","'per_gpu_work_v314.json'"),
    ])]
    derivations=[]
    for original,target,changes in plans:
        source,output=PREP/original,PREP/target
        body=source.read_text()
        for before,after in changes:
            assert body.count(before)==1,before
            body=body.replace(before,after)
        ast.parse(body)
        assert 'runs_mtp4_uni_v281' not in body and 'runs_mtp4_mem95_uni_v291' not in body
        with output.open('x') as stream:
            stream.write(body)
        derivations.append(dict(source=str(source),source_sha256=sha(source),
            derived=str(output),derived_sha256=sha(output),replacements=changes))
    proof=HERE/'audit_derivation_v313.json'
    write(proof,dict(derivations=derivations,source_only=True,
        scope='Canonical arithmetic, boundary policies, valid-ledger requirement, source/hardware/native-MTP counters, full attempt/context retention and per-GPU conservation unchanged. Correct both cohort and final wrapper namespace. Add six actual M32 policy startup guards. No numerical/performance/accuracy gate loosened.'))
    recipe=json.loads((PREP/'mtp4_mem95_uni_w480_m120_v291/closure_job_v292.json').read_text())
    assert all(sha(Path(p))==digest for p,digest in recipe['source_sha256'].items())
    recipe.update(label='adk-e2b-qat-MTP4-M32-mem95-state15-closed-audit-CPU-20261018-v313',
        decision='Conditional closed V312 audit only after terminal success, real480warm/120measure and valid original ledger. Retain all attempts and any context/task failures, require six source-matching M32 startup guards and native MTP counters, independently conserve per-GPU work.1CPU/4GiB/900s. No model/GPU, task-accuracy, causal speedup,600s/all-ten-minute or >50% promotion. Preserve failed/partial outcomes; never blindly repeat write-once reports.')
    recipe['command'][recipe['command'].index('--script')+1]=str(PREP/'retain_and_audit_v313.py')
    added=[Path(__file__),proof,PREP/'retain_and_audit_v313.py',PREP/'retain_and_audit_v314.py',
        *[HERE/name for name in ('prepare.py','job.json','run_spec.json','admission_decision.json','pre_admission_CPU.json','compaction_state_initial.json')]]
    recipe['source_sha256'].update({str(p):sha(p) for p in added})
    write(HERE/'closure_job_v313.json',recipe)
    print(json.dumps(dict(label=recipe['label'],source_pins=len(recipe['source_sha256']),enqueued=False,source_only=True)))
