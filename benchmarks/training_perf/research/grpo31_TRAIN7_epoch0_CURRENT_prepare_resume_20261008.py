"""Held original eight-call CURRENT ranges; join binds only real completed chunks."""
import argparse
import hashlib
import json
from pathlib import Path

import grpo31_TRAIN7_readout_v4_resume_20261008 as reader

HERE=Path(__file__).resolve().parent
PREFIX='grpo31-TRAIN7-independent-epoch0-resume-20261008'
AUDIT=HERE/(PREFIX+'-readout-audit-result-v2.json')
AUDIT_SHA='0ecb73c5c5ae1624595800825f0d784bda17b87a44a86518e9dccb62c06837e7'
AUDIT_PLAN=HERE/(PREFIX+'-readout-audit-admitted-plan-v5.json')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def link(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True);stream.write('\n')
    return link(path)


def audit():
    if sha(AUDIT)!=AUDIT_SHA:raise ValueError('Actual root original audit changed')
    value=json.loads(AUDIT.read_text());plan=json.loads(AUDIT_PLAN.read_text())
    if value['status']!='ACTUAL_CLOSED_ORIGINAL_TRAIN_EPOCH_AUDITED':raise ValueError('Original genuine audit required')
    if [(row['attempt_index'],row['calls']) for row in value['episodes']]!=[(0,22)]:
        raise ValueError('Exact earned attempt0/current-call count required')
    if value['GPU_manifest']!=plan['GPU_manifest'] or value['GPU_admitted_plan']!=plan['GPU_admitted_plan']:
        raise ValueError('Exact genuine GPU archive binding required')
    return value,plan


def candidate(mode,start=None,chunk_links=None):
    value,auditplan=audit();held=HERE/(PREFIX+'-readout-'+mode+'-preparation-v4.json')
    plan=json.loads(held.read_text())
    plan.update(root_source_admission=auditplan['root_source_admission'],
       GPU_manifest=auditplan['GPU_manifest'],GPU_admitted_plan=auditplan['GPU_admitted_plan'],
       observer_audit=link(AUDIT),attempt_index=0)
    if mode=='chunk':plan.update(call_start=start,call_count=min(8,22-start))
    else:
        if len(chunk_links)!=3:raise ValueError('All3genuine CURRENT chunks required')
        for index,item in enumerate(chunk_links):
            if sha(item['path'])!=item['sha256']:raise ValueError('Actual CURRENT chunk changed')
            chunk=json.loads(Path(item['path']).read_text())
            if not (chunk['status']=='ACTUAL_ORIGINAL_TRAIN_CURRENT_CHUNK_EXPORTED'
                and chunk['attempt_index']==0 and chunk['call_start']==index*8
                and chunk['call_count']==min(8,22-index*8) and chunk['observer_audit']==link(AUDIT)):
                raise ValueError('Original complete contiguous CURRENT chunks required')
        plan['CURRENT_chunks']=chunk_links
    additions={'root_source_admission','GPU_manifest','GPU_admitted_plan','observer_audit'}
    pins={plan[key]['path']:plan[key]['sha256'] for key in additions}
    if mode=='join':pins.update({item['path']:item['sha256'] for item in chunk_links})
    plan['source_sha256']={**plan['source_sha256'],str(held):sha(held),**pins}
    actual=reader.actual_path(plan,mode,0);suffix='-readout-'+mode+'-attempt0'
    if mode=='chunk':suffix+='-calls'+str(start)
    heldbinding=write(HERE/(PREFIX+suffix+'-root-binding-preparation-v1.json'),plan)
    output=HERE/(PREFIX+suffix+'-result-v1.json')
    label='grpo31_TRAIN7_fastapi13786_epoch0_CPU_'+('CURRENT_attempt0_calls'+str(start) if mode=='chunk' else 'CURRENT_join_attempt0')+'_resume_20261008_v1'
    mf=dict(label=label,gpus=[],kind='cpu',cpu_threads=1,worker_threads=1,max_ram_gib=.65,timeout_seconds=120,
       command=['/usr/bin/python3',str(Path(reader.__file__).resolve()),'--run','--mode',mode,'--epoch','0','--plan',str(actual),'--output',str(output)],
       environment={},source_sha256=plan['source_sha256'],default_off=True,dispatch_allowed=False,root_authorized_once=False,
       decision='Original retained audited TRAIN7 attempt0 '+('CURRENT bounded8call density/coverage export' if mode=='chunk' else 'complete CURRENT join')+'; no episode rerun, reward change, optimizer, summary-density or quality promotion.')
    manifest=write(HERE/(PREFIX+suffix+'-manifest-preparation-v1.json'),mf)
    return dict(binding_preparation=heldbinding,manifest_preparation=manifest,actual_CPU_plan_path=str(actual),actual_output_path=str(output))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--chunks',action='store_true')
    parser.add_argument('--join',nargs=3,type=Path);args=parser.parse_args()
    if args.chunks:print(json.dumps([candidate('chunk',start) for start in (0,8,16)]));return
    if args.join:print(json.dumps(candidate('join',chunk_links=[link(path) for path in args.join])));return
    print('DEFAULT_OFF')


if __name__=='__main__':main()
