"""Default-off offline recovery of one archived completed episode; never a v6 PASS."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import CodeType, FunctionType, SimpleNamespace
from typing import Literal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LAB=ROOT/'grpo_workstation_lab'
ADAPTERS=LAB/'adapters'
VENDOR=ROOT/'benchmarks/vendor/mini-swe-agent/src'
PREP=HERE/'grpo31-genuine-CPU-recovery-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'grpo31-genuine-CPU-recovery-resume-20261008-admitted-plan-v2.json'
ERROR="segments_from_capture() missing 2 required keyword-only arguments: 'task_id' and 'rollout_id'"
FORBIDDEN=('torch','numpy','vllm','transformers','triton','litellm','minisweagent')
_ARCHIVE_ADMITTED=False


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def frozen_functions(path,names,namespace):
    """Compile exact declared functions only; no module import or module side effect."""
    tree=ast.parse(Path(path).read_text())
    selected=[copy.deepcopy(n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    require({n.name for n in selected}==set(names),'Exact source function set changed: '+str(path))
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),namespace)
    return namespace


def projection_namespace():
    """Original neutral hosted projection, with exact source-bound pure functions."""
    cache=VENDOR/'minisweagent/models/utils/cache_control.py'
    anthropic=VENDOR/'minisweagent/models/utils/anthropic_utils.py'
    model=VENDOR/'minisweagent/models/litellm_model.py'
    capture_path=ADAPTERS/'real5_capture_runner_v2.py'
    ns=dict(copy=copy,warnings=__import__('warnings'),Literal=Literal)
    frozen_functions(cache,['_get_content_text','_clear_cache_control','_set_cache_control','set_cache_control'],ns)
    frozen_functions(anthropic,['_is_anthropic_thinking_block','_reorder_anthropic_thinking_blocks'],ns)
    class_node=next(n for n in ast.parse(model.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='LitellmModel')
    method=next(n for n in class_node.body if isinstance(n,ast.FunctionDef) and n.name=='_prepare_messages_for_api')
    isolated=ast.ClassDef(name='LitellmModel',bases=[],keywords=[],body=[copy.deepcopy(method)],decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[isolated],type_ignores=[])),str(model),'exec'),ns)
    frozen_functions(capture_path,['normalize_hosted_messages','install_message_preparation'],ns)
    original=ns['LitellmModel']._prepare_messages_for_api
    codes=[v for v in ns['install_message_preparation'].__code__.co_consts if isinstance(v,CodeType) and v.co_name=='prepared']
    require(len(codes)==1 and codes[0].co_freevars==('original',),'Exact original hosted wrapper closure required')
    cell=(lambda value:lambda:value)(original).__closure__[0]
    wrapper=FunctionType(codes[0],ns,'prepared',None,(cell,))
    instance=object.__new__(ns['LitellmModel']);instance.config=SimpleNamespace(set_cache_control=None)
    prepare=wrapper.__get__(instance,type(instance))
    capture=SimpleNamespace(normalize_hosted_messages=ns['normalize_hosted_messages'],install_message_preparation=ns['install_message_preparation'])
    projection=ADAPTERS/'summary_fidelity_API_projection_v1.py'
    pns=dict(__file__=str(projection),ROOT=ROOT,LAB=LAB,VENDOR=VENDOR,CAPTURE=capture_path,MODEL=model,
        RECEIPTS='summary_projection_receipts_v1.jsonl',Path=Path,json=json,hashlib=hashlib,copy=copy,
        marshal=__import__('marshal'),SOURCE_CAPTURE=capture,installed_prepare=lambda:prepare)
    frozen_functions(projection,['need','sha','indexed','source_pins','project','_validate_native'],pns)
    ident=next(n for n in ast.parse(projection.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='prepare_identity')
    ident=copy.deepcopy(ident);changed=0
    for index,node in enumerate(ident.body):
        if isinstance(node,ast.Import) and ast.unparse(node)=='import real5_capture_runner_v2 as capture':
            ident.body[index]=ast.parse('capture=SOURCE_CAPTURE').body[0];changed+=1
    require(changed==1,'Exact projection identity import seam required')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ident],type_ignores=[])),str(projection),'exec'),pns)
    v2path=ADAPTERS/'summary_fidelity_API_projection_v2.py'
    v2ns=dict(__file__=str(v2path),previous=SimpleNamespace(**pns),need=pns['need'],sha=pns['sha'],json=json,Path=Path,ROOT=ROOT)
    frozen_functions(v2path,['trajectory_config','_validate_native'],v2ns)
    def validate(run,raw):
        require(run.resolve().is_relative_to(LAB/'experiments') and read(run/'trajectory.json')==raw,'Exact archived trajectory required')
        context=read_rows(run/'context_requests.jsonl')
        require(len(context)==21 and all(r['request_kind']=='agent' for r in context),'Only this zero-summary recovery scope')
        for name in ('context_events.jsonl','summary_projection_receipts_v1.jsonl','grounded_summary_receipts_v1.jsonl','frozen_compactor_raw_calls.jsonl'):
            require(not (run/name).exists() or not (run/name).read_text().strip(),'No summary/compaction evidence may be omitted')
        value=v2ns['_validate_native'](run,raw)
        require(value['proof']['projection_records']==0,'Zero summary projection records required')
        return value['messages'],value['proof']
    return SimpleNamespace(validate_projection_receipts=validate,RECEIPTS='summary_projection_receipts_v1.jsonl'),pns


def read_rows(path):return [] if not Path(path).exists() else [json.loads(row) for row in Path(path).read_text().splitlines() if row.strip()]


def recover_episode(row,run,manifest,failure):
    """Exact canonical validation body plus its already-established defaults fix."""
    require(_ARCHIVE_ADMITTED is True,'Closed archived epoch/resource/source gates must precede any head join')
    import grpo31_genuine_authority_v2_resume_20261008 as authority
    sys.path[:0]=[str(ADAPTERS),str(LAB/'orchestration'),str(ROOT/'benchmarks')]
    import single5090_native_policy_verify_v1 as pp1
    import grounded_summary_compaction_v2 as grounded
    import grounded_summary_compaction_v1 as grounded_source
    def native_join(binding,body,response):
        require(_ARCHIVE_ADMITTED is True,'Offline archived admission required')
        authority.validate_binding(binding,live=False)
        return pp1.native_join(binding,body,response)
    common=SimpleNamespace(MODEL=authority.MODEL.name,ROOT=ROOT,load=read,rows=read_rows,sha=sha,require=require,native_join=native_join)
    projection,_=projection_namespace()
    fns=dict(json=json,math=math,hashlib=hashlib,MODEL=authority.MODEL.name)
    frozen_functions(ADAPTERS/'prepare_qat_rollouts.py',['_check_chunk_request','_finish_incremental','segments_from_capture'],fns)
    frozen_prepare=SimpleNamespace(**fns)
    source=ADAPTERS/'fresh_grounded_K6_group_entry_v1.py'
    ns=dict(c=common,grounded=grounded,grounded_source=grounded_source,projection=projection,frozen_prepare=frozen_prepare,
        FunctionType=FunctionType,json=json,math=math,hashlib=hashlib)
    frozen_functions(source,['digest','agent_case'],ns)
    tree=ast.parse(source.read_text());fn=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_episode'))
    inserted=0
    for index,node in enumerate(fn.body):
        if isinstance(node,ast.Assign) and ast.unparse(node).startswith('prepare = FunctionType('):
            fn.body.insert(index+1,ast.parse('prepare.__kwdefaults__ = frozen_prepare.segments_from_capture.__kwdefaults__').body[0]);inserted+=1;break
    require(inserted==1,'Exactly canonical existing recovery repair required')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(source),'exec'),ns)
    value=ns['validate_episode'](row,run,manifest)
    require(value['resolved'] is True and value['reward']==1 and value['all_agent_calls']==21 and value['all_agent_actions']==9821
        and value['actual_compactions']==0,'Exact graded task/all-action/zero-summary recovery scope')
    return dict(value,actual_wall_seconds=failure['actual_wall_seconds'],failure_counted=False,Docker_cleanup_verified=True)


def attempt_failure_gate(manifest,episode,failure,plan,binding):
    require(manifest['binding']==binding and manifest['bounded_attempt_index']==0 and len(manifest['episodes'])==6
        and [r['seed'] for r in manifest['episodes']]==plan['seeds'] and episode['planned_group_denominator']==6
        and episode['completed_attempts']==1 and episode['source_function_code_unchanged'] is True
        and failure['status']=='error' and failure['rollout_index']==0 and failure['seed']==plan['seeds'][0]
        and failure['error_type']=='TypeError' and failure['error']==ERROR and failure['failure_counted'] is True
        and failure['raw_artifacts_preserved'] is True and failure['Docker_cleanup_verified'] is True
        and all(episode[key] is False for key in ('optimizer_admission','K6_admission','full_cycle_admission')),
        'Only exact retained postcollection TypeError may be recovered')
    run=Path(manifest['episodes'][0]['output_directory'])
    require(read(run/'collection_attempt_result_v1.json')==failure and failure['output_directory']==str(run),
        'Original counted failure and exact attempt path must remain unchanged')
    for relative,digest in manifest['source_sha256'].items():require(sha(ROOT/relative)==digest,'Original episode source changed: '+relative)


def strict_closed_epoch(result,binding):
    for name in ('acting','summary'):
        owner=binding[name]['original_service_owner'];closure=result['closures'][name];terminal=closure['terminal']
        require(terminal['unit']==owner['unit'] and terminal['state'] in ('inactive','failed') and terminal['main_pid']==0
            and terminal['invocation_id'] in ('',owner['invocation_id']) and 'cleanup_failure' not in closure
            and closure['private_TMP']['created'] is True and closure['private_TMP']['removed'] is True,
            'Every archived service must be strictly owned and closed')
    c=result['closures']['episode'];o=c['observed'];docker=result['closures']['Docker']
    require(c['terminal_observed'] is True and c['no_unverified_signal'] is True and c['queue_leases_retained_through_wait'] is True
        and o['ActiveState'] in ('inactive','failed') and o['MainPID']=='0' and o['ControlGroup']==''
        and docker['reconciled'] is True and docker['owned_after']==[],'Strict episode/Docker closure required')


def recovery_tree(tree):
    """Explicit failed-receipt scope; all original native-density arithmetic is untouched."""
    tree=copy.deepcopy(tree)
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('archive_gate','complete_result_gate','assess')]
    counts=dict(receipt=0,phase=0,authority=0,failed_attempt=0,recover=0,closed_epoch=0,status=0,schema=0)
    for fn in functions:
        if fn.name=='archive_gate':
            for node in ast.walk(fn):
                if isinstance(node,ast.Compare) and ast.unparse(node)=="receipt['exit_code'] == 0":node.comparators[0].value=1;counts['receipt']+=1
        if fn.name=='complete_result_gate':
            for node in ast.walk(fn):
                if isinstance(node,ast.Call) and ast.unparse(node.func)=='require' and isinstance(node.args[1],ast.Constant) and node.args[1].value=='Original phase completion/lifetime gate failed':
                    node.args[0]=ast.parse("result['schema']=='grpo31_genuine_one_episode_phase_v1' and result['completed'] is False and result['error']==dict(type='ValueError',message='Original episode did not complete; retain failure') and 0<result['wall_seconds']<=3500 and result['original_episode_seconds']==1800 and result['planned_group_denominator']==6",mode='eval').body;counts['phase']+=1
        if fn.name=='assess':
            for index,statement in enumerate(fn.body):
                if isinstance(statement,ast.Assign) and ast.unparse(statement)=="actual = episode['result']":
                    statement.targets[0].id='failure';counts['failed_attempt']+=1
                if isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call) and ast.unparse(statement.value.func)=='require' and isinstance(statement.value.args[1],ast.Constant) and statement.value.args[1].value=='Original single attempt/real reward/denominator changed':
                    fn.body[index]=ast.parse('attempt_failure_gate(manifest,episode,failure,plan,binding)').body[0]
            for index,statement in enumerate(fn.body):
                if isinstance(statement,ast.Assign) and ast.unparse(statement)=="raw = read(run / 'result.json')":
                    fn.body[index+1:index+1]=ast.parse("require(raw['status']=='complete' and raw['verification']['resolved'] is True and raw['exit']['exit_status']=='Submitted' and bool(raw['exit']['submission']) and raw['patch_bytes']>0 and (run/'agent.patch').stat().st_size==raw['patch_bytes'],'Original completed public-graded submitted patch required')\nactual=recover_episode(manifest['episodes'][0],run,manifest,failure)").body;counts['recover']+=1;break
            for index,statement in enumerate(fn.body):
                if isinstance(statement,ast.Assign) and ast.unparse(statement)=="binding = read(output / 'genuine-binding.json')":
                    fn.body[index+1:index+1]=ast.parse('strict_closed_epoch(result,binding)').body;counts['closed_epoch']+=1;break
            for node in ast.walk(fn):
                if isinstance(node,ast.Import) and any(a.name=='grpo31_genuine_authority_v2_resume_20261008' for a in node.names):counts['authority']+=1
                if isinstance(node,ast.Constant) and node.value=='grpo31_genuine_one_episode_independent_readout_v1':node.value='grpo31_genuine_archived_CPU_recovery_readout_v1';counts['schema']+=1
                if isinstance(node,ast.Constant) and node.value=='ONE_ORIGINAL_EPISODE_DUAL_SCOPE_AND_ALL_ACTION_NATIVE_DENSITY_ADMITTED':node.value='ARCHIVED_ONE_ATTEMPT_POSTCOLLECTION_AND_ACTING_NATIVE_DENSITY_RECOVERED';counts['status']+=1
            # The original metadata gates all precede the recovered canonical body.
            for index,statement in enumerate(fn.body):
                if isinstance(statement,ast.Assign) and ast.unparse(statement)=="raw = read(run / 'result.json')":
                    fn.body[index+1:index+1]=ast.parse('mark_archived()').body;break
    require(all(n==1 for n in counts.values()),'Exact offline recovery seams changed: '+str(counts))
    return ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),counts


def run(spec,output):
    import grpo31_genuine_readout_v4_resume_20261008 as original
    for name,digest in spec['source_sha256'].items():require(sha(name)==digest,'Frozen recovery source changed: '+name)
    for key in ('GPU_manifest','GPU_admitted_plan','failure_analysis','original_failed_receipt','original_failed_phase','original_failed_attempt'):
        require(sha(spec[key]['path'])==spec[key]['sha256'],'Exact recovery evidence changed: '+key)
    require(Path(spec['original_failed_receipt']['path'])==original.JOB/'receipt.json','Exact original failed job required')
    tree,seams=recovery_tree(original._tree)
    global _ARCHIVE_ADMITTED
    _ARCHIVE_ADMITTED=False
    def mark_archived():
        global _ARCHIVE_ADMITTED
        _ARCHIVE_ADMITTED=True
    ns=dict(original.__dict__,args_plan=spec['__admitted_plan_path'],args_output=output,recover_episode=recover_episode,
        attempt_failure_gate=attempt_failure_gate,strict_closed_epoch=strict_closed_epoch,mark_archived=mark_archived)
    exec(compile(tree,__file__,'exec'),ns)
    result=ns['assess']()
    require(result['all_agent_calls']==21 and result['all_agent_actions']==9821 and result['actual_compactions']==0
        and result['resolved'] is True,'Exact offline acting-only recovery scope')
    result.update(recovery_source_sha256=sha(__file__),recovery_plan_sha256=sha(spec['__admitted_plan_path']),recovery_source_seams=seams,
        original_GPU_receipt_status='FAILED_RETAINED',original_GPU_receipt_exit_code=1,original_postcollection_error=ERROR,
        original_GPU_completion_promoted=False,offline_archived_epoch=True,expired_handles_queried_as_live=False,
        new_HTTP_requests=0,new_rollouts=0,new_optimizer_steps=0,same_attempt_counted_once=True,
        summary_calls=0,summary_density_qualified=False,summary_behavior_qualified=False,
        native_density_scope='All 9821 ACTING selected actions from 21 original archived HTTP calls; shared-backbone current-native head proof, not independent full-policy forward.',
        original_failed_evidence={key:spec[key] for key in ('original_failed_receipt','original_failed_phase','original_failed_attempt')})
    result['scope']='Offline recovery of exactly one archived original BASE1800s/60step/32768 attempt. Both services were source/geometry/epoch/affinity/lifetime validated and owned-closed; zero summary calls gives no summary qualification. Original v6 queue/phase/failure remain failed. No K6 variance, optimizer/learner/export/restore/update/fullcycle/quality/performance/hardware-limit admission.'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"service_calls":0,"framework_imports":0,"payload_reads":0}');return
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    def alarm(signum,frame):raise TimeoutError('Original110s recovery CPU bound exceeded')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,110)
    require(args.plan.resolve()==ADMITTED and args.output.resolve().parent==HERE and not args.output.exists(),'Exact admitted plan and new append-only research output required')
    spec=read(args.plan);prepared=read(PREP)
    require(set(spec)-set(prepared)=={'root_source_admission'} and spec['dispatch_admitted'] is True and spec['default_off'] is False,'Explicit narrow root CPU admission required')
    for key,value in prepared.items():
        if key not in ('source_sha256','dispatch_admitted','default_off'):require(spec[key]==value,'Protected recovery prespec changed: '+key)
    require(all(spec['source_sha256'].get(k)==v for k,v in prepared['source_sha256'].items()),'Original recovery source pins required')
    admission=spec['root_source_admission'];require(set(admission)=={'path','sha256'} and sha(admission['path'])==admission['sha256'],'Pinned root source admission required')
    spec['__admitted_plan_path']=str(args.plan);result=run(spec,args.output)
    require(not any(n in sys.modules for n in FORBIDDEN),'Recovery must remain stdlib-only')
    result['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0,service_calls=0,model_payload_bytes_read=0)
    require(result['CPU_resources']['wall_seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Strict CPU resource cap exceeded')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=result['status'],CPU_resources=result['CPU_resources'])))


if __name__=='__main__':main()
