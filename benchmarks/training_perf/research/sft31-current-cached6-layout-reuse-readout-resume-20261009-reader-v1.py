"""Default-off source-only preparation. Actual output/payload analysis stays held."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import resource
import signal

HERE=Path(__file__).resolve().parent
PREP=HERE/'sft31-current-cached6-layout-reuse-readout-resume-20261009-preparation-v1.json'
MAX=4*2**20

def require(ok,why):
    if not ok:raise ValueError(why)

def small(path):
    path=Path(path);require(path.is_file() and path.stat().st_size<=MAX,'Small source/metadata only: '+str(path))
    return path.read_bytes()

def read(path):return json.loads(small(path))
def sha(path):return hashlib.sha256(small(path)).hexdigest()

def source_check(path):
    require(Path(path).resolve()==PREP,'Exact new held source-check plan')
    p=read(path)
    require(p['default_off'] is True and p['analysis_allowed'] is False and p['dispatch_allowed'] is False,'Held source-only plan')
    for name,digest in p['small_source_sha256'].items():require(sha(name)==digest,'Pinned source drift: '+name)
    a=read(p['pair_admitted_plan']['path']);m=read(p['pair_manifest']['path']);s=read(p['source_proof']['path']);held=read(p['pair_held_preparation'])
    require(sha(p['pair_admitted_plan']['path'])==p['pair_admitted_plan']['sha256'] and sha(p['pair_manifest']['path'])==p['pair_manifest']['sha256'],'Exact current AP/MF')
    require(a['schema']=='current_cached6_immutable_CPU_layout_reuse_pair_preparation_v1' and a['job_label']==m['label']==p['GPU_job_label'],'Exact current cache pair schema/job')
    require(a['default_off'] is False and a['dispatch_allowed'] is True and a['hold_reason'] is None and m['default_off'] is False and m['dispatch_allowed'] is True,'Literal root admission')
    require(set(a)==set(held)|{'root_source_admission'} and all(a[k]==v for k,v in held.items() if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')),'Protected held workload/cache/resources')
    review=a['root_source_admission'];require(sha(review['path'])==review['sha256'],'Root source-review pin')
    require(a['source_sha256']=={**held['source_sha256'],p['pair_held_preparation']:sha(p['pair_held_preparation']),review['path']:review['sha256']},'Exact held-to-AP source closure')
    require(m['source_sha256']=={**a['source_sha256'],p['pair_admitted_plan']['path']:sha(p['pair_admitted_plan']['path'])},'Exact AP-to-MF closure')
    require(m['command']==p['outer_manifest_command'] and m['gpus']==list(range(6)) and m['kind']=='performance' and m['diagnostic_timing'] is False,'Exact outer controller/AP route')
    require(a['worker_arguments_by_arm']['control']==a['worker_arguments_by_arm']['candidate']==p['SFT_arguments'] and a['endpoint_updates']=={'control':6,'candidate':6},'Both arms same current six-update workload')
    require(not any(x in p['SFT_arguments'] for x in ('--quality-inputs','--quality-inputs-sha256','--profile')),'No NLL/profiler contamination')
    require(a['source_inverse']['original_SFT_row_only_source_both_arms_SHA256']==s['original_SFT_row_only_source_sha256']==p['executed_SFT_source_sha256_both_arms'] and s['same_row_only_training_source_both_arms'] is True,'Both source contracts are row-only')
    selected=small(a['selected_worker_snapshot']).decode();before='        policy, _ = factory.init_policy(policy, base)';after='        policy, _ = _row_only_init_policy(factory, policy, base)'
    require(selected.count(before)==1 and after not in selected,'Unique original initializer seam')
    changed=selected.replace(before,after,1);require(changed.replace(after,before,1)==selected and hashlib.sha256(changed.encode()).hexdigest()==p['executed_SFT_source_sha256_both_arms'],'Whole-source row-only inverse')
    ast.parse(changed)
    limits=a['pair_resource_envelope'];require([limits[k] for k in ('per_rank_worker_seconds','per_child_torchrun_seconds','pair_controller_seconds','queue_seconds')]==[600,630,1380,1440] and m['timeout_seconds']==1440,'Actual bounded pair limits')
    require(a['layout_reuse']['cap_bytes_per_rank']==16535715840 and a['layout_reuse']['unique_groups']==240,'Exact CPU residency contract')
    return dict(status='PASS_SOURCE_ONLY_ACTUAL_PAIR_ANALYSIS_HELD',default_off=True,analysis_allowed=False,dispatch_allowed=False,small_pins_checked=len(p['small_source_sha256']),both_arms_row_only_source_sha256=p['executed_SFT_source_sha256_both_arms'],actual_output_or_tensor_reads=0,framework_imports=0,GPU_calls=0,qualification=False)

def main():
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20));signal.alarm(90)
    cli=argparse.ArgumentParser();cli.add_argument('--source-check',action='store_true');cli.add_argument('--plan',type=Path);cli.add_argument('--output',type=Path);a=cli.parse_args()
    value=source_check(a.plan) if a.source_check else dict(default_off=True,analysis_allowed=False,dispatch_allowed=False,framework_imports=0,GPU_calls=0)
    if a.output:
        require(a.source_check and a.output.parent.resolve()==HERE and a.output.name.startswith('sft31-current-cached6-layout-reuse-readout-resume-20261009-'),'New owned source-proof output only')
        with a.output.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps(value))

if __name__=='__main__':main()
