"""Strict retained ACTING diagnostic readout; C0 and exact cleanup are required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import FunctionType, SimpleNamespace

import grpo31_SHARED_BASE_retained_CPU_readout_resume_20261008 as original

HERE, ROOT, ADAPTERS = original.HERE, original.ROOT, original.ADAPTERS
PREFIX = 'grpo31-ACTING-observer-profile-'
MODES = ('original_control', 'wall', 'ranges')
require, sha, read = original.require, original.sha, original.read


def route(mode):
    require(mode in MODES, 'One frozen ACTING diagnostic mode')
    return (HERE / (PREFIX+'CPU-'+mode+'-ready-preparation-v1.json'),
        HERE / (PREFIX+'CPU-'+mode+'-admitted-plan-v1.json'),
        HERE / (PREFIX+'CPU-'+mode+'-result-v1.json'))


def receipt_reader():
    # Only the artifact subdirectory/format-role tag changes from summary to
    # request. The original chat request ID, CURRENT math and owner guards stay.
    function=original.receipt_case
    constants=function.__code__.co_consts
    require(constants.count('summary')==1,'One shared format-routing constant')
    code=function.__code__.replace(co_consts=tuple('request' if x=='summary' else x for x in constants))
    require(code.replace(co_consts=constants)==function.__code__, 'Original receipt bytecode inverse')
    return FunctionType(code,original.__dict__,function.__name__,function.__defaults__,function.__closure__)


def late_seal(artifact,mode):
    paths=[]
    for directory in ('capture','resident','imports','request'):
        folder=artifact/directory
        require(folder.is_dir() and not folder.is_symlink(),'Original retained evidence directory')
        paths.extend(p for p in folder.iterdir() if p.is_file())
    paths.extend(artifact.glob('ACTING-observer-*.json'))
    require(len(paths)==len(set(paths)) and len(paths)<=7000,'Bounded distinct retained evidence inventory')
    normal=0;trace=0;sealed={}
    for path in sorted(paths):
        require(not path.is_symlink() and path.resolve().is_relative_to(artifact), 'Retained evidence path escape')
        size=path.stat().st_size
        if path.name.startswith('ACTING-observer-trace-'):
            trace+=size;require(mode=='ranges' and trace<=128*2**20,'Original bounded ranges trace')
        else:
            normal+=size;require(size<=2*2**20 and normal<=64*2**20,'Bounded original metadata/witness bytes')
        sealed[str(path)]=sha(path)
    return sealed,dict(files=len(paths),normal_bytes=normal,trace_bytes=trace,
        numerical_files_hashed_only_inside_admitted_CPU_job=True)


def assess(plan):
    mode=plan['mode'];evidence=plan['evidence']
    job,launch,receipt,phase=(read(evidence[name]['path']) for name in ('GPU_job','GPU_launch','GPU_receipt','GPU_phase'))
    require(receipt['exit_code']==0 and receipt['timed_out'] is False
        and receipt.get('resource_violation') is None and phase['error'] is None
        and phase['mode']==mode and phase['result'] is not None and phase['cleanup'] is not None,
        'Genuine completed original ACTING diagnostic GPU C0 only')
    require(launch['job_sha256']==sha(evidence['GPU_job']['path'])
        and launch['source_sha256']==job['source_sha256'] and job['gpus']==launch['gpus']==[5]
        and job['kind']=='diagnostic' and job['timeout_seconds']==650
        and job['cpu_threads']==9 and job['worker_threads']==1 and job['max_ram_gib']==68
        and job['max_gpu_memory_mib']=={'5':30000}, 'Actual original bounded queue/source/G5 scope')
    artifact=Path(plan['artifact']);require(phase['service_artifact_root']==str(artifact),'Exact fresh service artifact')
    manifest,owner=read(artifact/'manifest.json'),read(artifact/'parent_owned_v1.json')
    template=read(plan['held_service_template']['path'])
    require(manifest==dict(template,root_authorized_once=True)
        and manifest['acting_observer_profile_mode']==mode
        and manifest['resource_request']['physical_gpu_indices']==[5]
        and manifest['current_head_capture']['policy_version']=='base'
        and manifest['policy_version']=='base' and manifest['frozen_policy'] is False
        and manifest['current_head_capture']['base_checkpoint_sha256']==original.BASE_SHA,
        'Exact actual fresh immutable BASE ACTING template')
    cleanup=phase['cleanup'];terminal=cleanup['terminal'];tmp=cleanup['private_TMP']
    witness=tmp['witness'];path=Path(witness['path'])
    require(terminal['main_pid']==0 and tmp['created'] is True and tmp['removed'] is True
        and path==Path(manifest['private_TMP']) and not path.exists() and not path.is_symlink()
        and witness['id']==manifest['id'] and witness['unit']==owner['unit']==manifest['unit']
        and witness['invocation_id']==owner['invocation_id'] and witness['uid']==os.getuid(),
        'Original exact owned terminal/private TMP cleanup required')
    launch_attempt=read(artifact/'parent_launch_attempt_v2.json')
    cores=launch_attempt['service_CPU_affinity'];controller=launch_attempt['controller_CPU_affinity']
    require(len(cores)==8 and len(controller)==1 and not set(cores)&set(controller)
        and sorted(cores+controller)==sorted(launch['cores'])
        and launch_attempt['hard_service_lifetime_seconds']==600
        and launch_attempt['hard_stop_seconds']==20,'Actual queue-assigned disjoint8+1 CPU ownership')
    sealed,inventory=late_seal(artifact,mode)
    residents=list((artifact/'resident').glob('resident-pp0-*.json'))
    require(len(residents)==1,'One original physical PP1 resident')
    resident=read(residents[0]);density,parity,validate=original.pure_functions();validate(resident)
    nonce=original.original_function(ADAPTERS/'native_current_head_verify_v2.py','activation_nonce',
        {'re':re,'source':SimpleNamespace(require=require,load=read,sha=sha,ROOT=ROOT,LAB=ROOT/'grpo_workstation_lab')})
    require(nonce(artifact,manifest,{'pid':resident['pid']},owner['invocation_id'],resident)==resident['boot_id'],
        'Original activation/import and actual resident identity')
    install=read(artifact/'imports'/('current-head-'+str(resident['pid'])+'.json'))
    require(install['pid']==resident['pid'] and install['invocation_id']==owner['invocation_id']
        and install['manifest_sha256']==sha(artifact/'manifest.json')
        and install['source_sha256']==manifest['source_sha256'] and install['density_basis']==original.BASIS
        and install['trace_replay_enabled'] is False and install['policy_unchanged_single_update_required'] is True,
        'Actual original independent CURRENT install')
    case=receipt_reader()(artifact,'request',manifest,owner,resident,density,parity)
    fixture=read(plan['fixed_original_operand']['path']);body=read(artifact/'request/request.json')
    baseline=json.loads(fixture['baseline_response_body_utf8'])
    require((artifact/'request/request-body.raw.json').read_bytes()==fixture['request_body_utf8'].encode()
        and case['prompt_token_ids']==baseline['prompt_token_ids'] and case['prompt_tokens']==2626
        and body['max_tokens']==2048 and body['seed']==2026092902 and body['n']==1
        and len(body['tools'])==1 and 0<case['tokens']<=2048
        and phase['result']['episode_replay'] is False,'Exact original first ACTING body/seed/controls; no episode replay')
    native=case['native_request_id'];native_digest=hashlib.sha256(native.encode()).hexdigest()[:24]
    all_capture={p.name for p in (artifact/'capture').iterdir() if p.is_file()}
    selected_terminal=[p for p in (artifact/'capture').glob('terminal-*.json')
        if read(p)['request_id']==case['response_id']]
    require(len(selected_terminal)==1 and len(list((artifact/'capture').glob('terminal-*.json')))==1,
        'One complete chat terminal; no omitted lifecycle rows')
    expected={prefix+'-'+str(resident['pid'])+'-'+native_digest+'-'+str(i)+'.json'
        for prefix in ('worker','current-head-raw','current-head-worker') for i in range(case['tokens'])}
    require(all_capture==expected|{selected_terminal[0].name},'All and only actual original action witnesses; no duplicate/unmatched rows')
    timing=list(artifact.glob('ACTING-observer-timing-*.json'));profiler=list(artifact.glob('ACTING-observer-profiler-*.json'))
    require(len(timing)==(0 if mode=='original_control' else 1),'Exact mode timing witness coverage')
    timed=read(timing[0]) if timing else None
    if timed:
        require(timed['native_request_id']==native and timed['mode']==mode
            and timed['service_manifest_sha256']==sha(artifact/'manifest.json')
            and timed['native_CURRENT_function_bytecode_unchanged'] is True,
            'Same actual request/timing source scope')
        stages=timed['stages'];n=case['tokens']
        for name,count in [('full_row_copy_sync_numpy_bytes',2*n),('independent_FP32_head_math_and_scalar_sync',n),
            ('full_row_SHA256_constructor',2*n),('source_file_read_and_SHA256',2*n),
            ('witness_encode_write_flush_fsync:current-head-raw',n),('witness_encode_write_flush_fsync:current-head-worker',n),
            ('witness_encode_write_flush_fsync:worker',n)]:
            require(stages[name]['count']==count and stages[name]['exceptions']==0,'Exact original stage/action count: '+name)
    traced=read(profiler[0]) if profiler else None
    require(len(profiler)==(1 if mode=='ranges' else 0),'Exact profiler mode evidence')
    if traced:
        require(traced['maximum_events']==40000 and traced['event_count']<=40000
            and traced['traced_native_calls']<=8 and traced['trace_bytes']<=128*2**20
            and traced['profiler_may_add_synchronization'] is True,'Original explicit bounded diagnostic profiler')
    for name,digest in sealed.items():require(sha(name)==digest,'Late-sealed witness changed during CPU verification')
    baseline_tokens=baseline['choices'][0]['token_ids'];matched=[];equal=True
    for i,(old,new) in enumerate(zip(baseline_tokens,case['generated_token_ids'])):
        equal=equal and old==new
        if equal:matched.append(i)
    case.pop('prompt_token_ids')
    return dict(schema='ACTING_original_fixed_call_retained_CPU_readout_v1',status='STRICT_ACTING_FIXED_CALL_WITNESSES_CHECKED',
        mode=mode,actual_GPU_exit_code=0,actual_exact_cleanup_verified=True,physical_owner=owner,
        ACTING=case,timing=timed,profiler=traced,late_sealed_source_sha256=sealed,evidence_inventory=inventory,
        matched_original_selected_action_prefix=matched,baseline_output_tokens=len(baseline_tokens),
        exact_output_tokens_diagnostic=case['generated_token_ids']==baseline_tokens,
        earned_scope='One unchanged fixed first ACTING diagnostic request: native/chat/token/neutral sampling, zero-BASE all60 selected resident and original selected CURRENT head coverage.',
        higher_precision_or_full_logits_reference_retained=False,independent_full_policy_density_qualified=False,
        timing_is_descriptive=True,whole_cycle_or_hardware_limit_or_quality_qualified=False,
        optimizer_admission=False,K6_admission=False,original_episode_replayed=False,
        performance_qualified=False,original_pending_epochs=[2,3,4,5])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('DEFAULT_OFF');return
    modes=[m for m in MODES if args.plan and args.plan.resolve()==route(m)[1]]
    require(len(modes)==1 and args.output and args.output.resolve()==route(modes[0])[2],'Exact appended CPU route')
    prep,actual,_=route(modes[0]);ns=dict(original.__dict__,__file__=str(Path(__file__).resolve()),PREP=prep,ACTUAL=actual,assess=assess)
    for name in ('admission','main'):
        f=original.__dict__[name];ns[name]=FunctionType(f.__code__,ns,f.__name__,f.__defaults__,f.__closure__)
    ns['main']()


if __name__=='__main__':main()
