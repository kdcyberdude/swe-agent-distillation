"""Default-off actor-only epoch/capacity/native-head readout; no GRPO cycle."""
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
import sys
import time
from types import FunctionType, SimpleNamespace

import grpo31_actor_gpu5_core_resume_20261008 as core
import grpo31_actor_gpu5_phase_v2_resume_20261008 as phase

ROOT, HERE = core.ROOT, Path(__file__).resolve().parent
UUID = 'GPU-1738707b-dfa6-96df-839a-a291d4272011'
require, read = core.require, core.read


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(spec):
    require(set(spec) == {'path', 'sha256'} and sha(spec['path']) == spec['sha256'], 'Changed pinned input')
    return read(spec['path'])


def actor_only_verifier():
    """Reuse complete original strict verifier; never invent a summary service.

    The unchanged source validator's one scope loop is limited to ACTING only.
    This object is explicitly ineligible as a real task episode/group binding.
    Native V2 activation nonce, every token/row, source, selected resident byte,
    current logit and original mean/max density gates all remain unchanged.
    """
    sys.path.insert(0, str(core.ADAPTERS))
    import single5090_native_policy_verify_v1 as original
    validator = ast.parse((core.ADAPTERS / 'single5090_native_policy_geometry_v1.py').read_text())
    validator = next(node for node in validator.body if isinstance(node, ast.FunctionDef) and node.name == 'validate_binding')
    validator = copy.deepcopy(validator); count = 0
    for node in ast.walk(validator):
        if isinstance(node, ast.For) and ast.unparse(node.iter) == "('acting', 'summary')":
            node.iter = ast.Tuple(elts=[ast.Constant('acting')], ctx=ast.Load()); count += 1
    require(count == 1, 'One original ACTING/SUMMARY scope boundary required')
    namespace = dict(original.geometry.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[validator], type_ignores=[])), __file__, 'exec'), namespace)
    acting_gate = namespace['validate_binding']
    proxy_geometry = SimpleNamespace(**{**original.geometry.__dict__, 'validate_binding': acting_gate})
    base = original._verify_base
    capture = SimpleNamespace(**{**base.__globals__['capture'].__dict__, 'validate_binding': acting_gate})
    bounded_base = FunctionType(base.__code__, {**base.__globals__, 'capture': capture},
        base.__name__, base.__defaults__, base.__closure__)
    bounded_base.__kwdefaults__ = base.__kwdefaults__
    parity_diagnostic = {}
    original_parity = base.__globals__['source'].parity
    def observed_parity(current, behavior):
        value = original_parity(current, behavior)
        parity_diagnostic.update(metrics=value, current_native_logprobs=list(current), behavior_logprobs=list(behavior))
        return value
    parity_source = SimpleNamespace(**{**bounded_base.__globals__['source'].__dict__, 'parity': observed_parity})
    bounded_base = FunctionType(bounded_base.__code__, {**bounded_base.__globals__, 'source': parity_source},
        bounded_base.__name__, bounded_base.__defaults__, bounded_base.__closure__)
    provided = SimpleNamespace(**{**original.__dict__, 'geometry': proxy_geometry, '_verify_base': bounded_base})
    node = next(node for node in core._tree.body if isinstance(node, ast.FunctionDef) and node.name == 'verify_call')
    node = copy.deepcopy(node); count = 0
    for index, statement in enumerate(node.body):
        if isinstance(statement, ast.Import) and ast.unparse(statement) == 'import single5090_native_policy_verify_v1 as original':
            node.body[index] = ast.parse('original = provided_original').body[0]; count += 1
    require(count == 1, 'One private verifier namespace seam required')
    namespace = dict(core.__dict__, provided_original=provided)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), __file__, 'exec'), namespace)
    return namespace['verify_call'], acting_gate, validator, node, parity_diagnostic


def admit(jobpath, spec):
    require(jobpath == ROOT/'benchmarks/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_phase_resume_20261008_v3', 'Exact future actor job required')
    preparation = pin(spec['GPU_preparation']); prepared_manifest = pin(spec['GPU_manifest_preparation'])
    job, launch, receipt, result = [read(jobpath/name) for name in ('job.json','launch.json','receipt.json','worker/result.json')]
    manifest = pin(spec['GPU_manifest'])
    require(job == manifest and job['label'] == jobpath.name == receipt['label'], 'Exact archived job/manifest differs')
    for key, value in prepared_manifest.items():
        if key not in ('source_sha256','dispatch_admitted','default_off'):
            require(job[key] == value, 'Prepared manifest changed: ' + key)
    require(set(job) == set(prepared_manifest) and job['dispatch_admitted'] is True and job['default_off'] is False
        and all(job['source_sha256'].get(name)==digest for name,digest in prepared_manifest['source_sha256'].items()), 'Exact dispatch/pin superset differs')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=900, 'Original strict900s budget/resource gate failed')
    actual = [value.replace('{output}', str(jobpath/'worker')) for value in job['command']]
    require(launch['command']==receipt['command']==actual and launch['gpus']==receipt['gpus']==job['gpus']==[5]
        and launch['uuids']==[UUID] and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID
        and len(set(launch['cores']))==len(launch['cores'])==9 and job['cpu_threads']==9 and job['worker_threads']==1
        and job['max_ram_gib']==68 and job['max_gpu_memory_mib']=={'5':30000}
        and job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['environment']=={}, 'Physical GPU5/current diagnostic allocation differs')
    require(launch['source_sha256']==job['source_sha256'], 'Actual source closure differs')
    for name, digest in job['source_sha256'].items():
        require(sha(jobpath/'sources'/digest)==digest and sha(name)==digest, 'Changed source archive/current path: '+name)
    plan_path = HERE/'grpo31-actor-gpu5-resume-20261008-admitted-plan-v3.json'
    require(job['source_sha256'][str(plan_path)]==spec['GPU_admitted_plan']['sha256'], 'Actual plan pin differs')
    plan = pin(spec['GPU_admitted_plan'])
    require(set(plan)-set(preparation)=={'root_source_admission'} and plan['dispatch_admitted'] is True and plan['default_off'] is False,
        'Exact root-admission fields differ')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted','default_off','source_sha256'):require(plan[key]==value,'Protected GPU preparation changed: '+key)
    require(all(plan['source_sha256'].get(name)==digest for name,digest in preparation['source_sha256'].items())
        and job['source_sha256']==dict(plan['source_sha256'],**{str(plan_path):sha(plan_path)}), 'Complete original source closure required')
    pin(plan['root_source_admission'])
    require(result['schema']=='grpo31_actor_gpu5_phase_result_v1' and result['error'] is None
        and result['result']['status']=='current31b_balanced_capacity_and_raw_short_request_complete'
        and 0<result['elapsed_seconds']<=880 and result['cleanup'] is not None
        and result['unresolved_launch_uses_hard_child_auto_stop'] is False
        and all(result[key] is False for key in ('optimizer_admission','K6_admission','strict_native_density_qualified')),
        'Completed actor-only diagnostic witness required')
    require(result['queue_lease']['job_sha256']==sha(jobpath/'job.json')
        and result['queue_lease']['admitted_plan']=={'path':str(plan_path),'sha256':sha(plan_path)}
        and set(result['queue_lease']['inherited_lock_descriptors'])=={
            str(core.LAB/'orchestration/lease.lock'),str(core.LAB/'orchestration/gpu-leases'/f'{UUID}.lock')}, 'Inherited queue lease/source epoch differs')
    artifact = Path(result['service_artifact_root'])
    template = pin(preparation['service_template'])
    require(artifact==Path(template['resource_request']['artifact_root']), 'Unexpected service artifact root')
    manifest = read(artifact/'manifest.json')
    require(manifest==dict(template,root_authorized_once=True), 'Sealed actual service manifest differs')
    core.preflight(artifact/'manifest.json','actor')
    owner = read(artifact/'parent_owned_v1.json'); attempt=read(artifact/'parent_launch_attempt_v2.json')
    require(owner['unit']==manifest['unit'] and owner['main_pid']>1 and owner['main_start_ticks']>0
        and len(owner['invocation_id'])==32 and owner['unit'] in Path(owner['control_group']).parts
        and owner['allowed_cmdlines']==[manifest['command'][2:],manifest['actor_argv'],
            [str(ROOT/'benchmarks/.venv/bin/python'),*manifest['actor_argv']]], 'Saved exact ownership epoch differs')
    require(attempt['argv']==phase.service_argv(manifest,launch['cores'][:8])
        and attempt['service_CPU_affinity']==launch['cores'][:8] and attempt['controller_CPU_affinity']==launch['cores'][8:]
        and attempt['child_memory_limit_bytes']==64*2**30 and attempt['child_RSS_outside_parent_process_group'] is True
        and attempt['controller_and_HTTP_child_address_space_cap_each_bytes']==2**30
        and attempt['hard_service_lifetime_seconds']==840 and attempt['hard_stop_seconds']==20, 'Actual bounded child resources differ')
    require(read(artifact/'parent_launch_return_v2.json')['returncode']==0
        and read(artifact/'parent_admission_v1.json')['manifest_sha256']==sha(artifact/'manifest.json')
        and read(artifact/'ready_v2.json')['owner']==owner and read(artifact/'ready_v2.json')['elapsed_seconds']<=220,
        'Actual startup/admission proof differs')
    terminal=result['cleanup']['terminal']; tmp=result['cleanup']['private_TMP']
    require(terminal['unit']==owner['unit'] and terminal['state'] in ('inactive','failed') and terminal['main_pid']==0
        and terminal['invocation_id'] in ('',owner['invocation_id']) and tmp['created'] is True and tmp['removed'] is True
        and tmp['witness']['path']==manifest['private_TMP'] and tmp['witness']['unit']==owner['unit']
        and tmp['witness']['invocation_id']==owner['invocation_id'] and not Path(manifest['private_TMP']).exists(), 'Exact original cleanup/TMP closure absent')
    capacity_path=artifact/'capacity/result.json'
    capacity=core.balanced_gate({'path':str(capacity_path),'sha256':sha(capacity_path)},artifact/'manifest.json')
    require(capacity==result['result']['capacity'] and int(capacity['actual_GPU_mapping'][2])<=30000,
        'Capacity/physical memory mapping differs')
    short=phase.raw_short_gate(artifact/'short',manifest)
    require(short==result['result']['short'], 'Unchanged finite neutral request differs')
    request=read(artifact/'short/request.json');response=read(artifact/'short/response.json');transport=read(artifact/'short/transport.json')
    request_raw=(artifact/'short/request-body.raw.json').read_bytes();response_raw=(artifact/'short/response-body.raw.json').read_bytes()
    require(json.loads(request_raw)==request and json.loads(response_raw)==response
        and transport['raw_request_body_sha256']==hashlib.sha256(request_raw).hexdigest()
        and transport['raw_response_body_sha256']==hashlib.sha256(response_raw).hexdigest()
        and transport['body_sha256']==sha(artifact/'short/request.json') and transport['response_sha256']==sha(artifact/'short/response.json')
        and transport['status']==200 and transport['owner']==owner and transport['manifest_sha256']==sha(artifact/'manifest.json')
        and transport['endpoint']=='/v1/chat/completions' and 0<transport['elapsed_seconds']<=35, 'Actual raw HTTP/owner/request epoch differs')
    return job, launch, receipt, result, manifest, owner, artifact, request_raw, response_raw


def analyze(jobpath, spec, output):
    job,launch,receipt,result,manifest,owner,artifact,request_raw,response_raw = admit(jobpath,spec)
    response=json.loads(response_raw);prompt=response['prompt_token_ids'];tokens=response['choices'][0]['token_ids']
    residents=list((artifact/'resident').glob('resident-pp0-*.json'))
    require(len(residents)==1,'One actual all60 PP1 resident required')
    resident=read(residents[0]);worker={'pid':resident['pid'],'pp_rank':0,'resident_path':str(residents[0]),'resident_sha256':sha(residents[0])}
    binding={'schema_version':2,'root_authorized_once':True,'native_policy_geometry':manifest['native_policy_geometry'],
        'scope':'ACTOR_PHASE_ONLY_NOT_AN_EPISODE_OR_GROUP_BINDING','original_episode_binding_eligible':False,
        'acting':{'artifact_root':str(artifact),'base_url':'http://127.0.0.1:8055/v1','owner_path':str(artifact/'parent_owned_v1.json'),
            'unit':owner['unit'],'original_service_owner':owner,'server_config_sha256':sha(artifact/'server_config.json'),
            'native_capture_required':True,'workers':[worker]},
        'policy':{'version':'base','alias':core.MODEL.name,'checkpoint':manifest['current_head_capture']['policy_checkpoint']},
        'current_checkpoint_full_hash_and_identity':{'path':str(artifact/'current_model_stat_header_witness.json'),'sha256':sha(artifact/'current_model_stat_header_witness.json')}}
    case={'prompt':prompt,'generated':tokens,'action_positions':list(range(len(prompt),len(prompt)+len(tokens))),
        'server_scores':[row['logprob'] for row in response['choices'][0]['logprobs']['content']]}
    http={'http_status':200,'endpoint':binding['acting']['base_url']+'/chat/completions',
        'request_body_utf8':request_raw.decode(),'response_body_utf8':response_raw.decode(),
        'request_body_sha256':hashlib.sha256(request_raw).hexdigest(),'response_body_sha256':hashlib.sha256(response_raw).hexdigest()}
    # This is an explicit new transport view of exact original bytes, not a
    # rewritten old receipt and never a fabricated SUMMARY service binding.
    transport_path=output.with_name(output.stem+'-raw-http-view.json');core.write(transport_path,http)
    verify, _, _, _, parity_diagnostic=actor_only_verifier()
    strict_failure=None
    try:
        density=verify(binding,case,{'path':str(transport_path),'sha256':sha(transport_path)},
            {'path':str(artifact/'capacity/result.json'),'sha256':sha(artifact/'capacity/result.json')})
    except ValueError as error:
        if str(error) != 'Unchanged strict mean0.02/max0.10 failed on PP1' or not parity_diagnostic:
            raise
        strict_failure=str(error);density={'strict_current_native_vs_behavior':parity_diagnostic['metrics'],
            'shared_backbone_not_independent_full_policy_forward':True,'full_resident_weights_byte_equivalence_claim':False}
    strict_pass=density['strict_current_native_vs_behavior']['strict_selected_actions_pass']
    require(strict_pass == (strict_failure is None),'Original strict density verdict inconsistent')
    require(density['shared_backbone_not_independent_full_policy_forward'] is True
        and density['full_resident_weights_byte_equivalence_claim'] is False,'Native head scope promoted')
    parity_diagnostic['per_action_errors']=[{'index':index,'token':tokens[index],'absolute_error':abs(current-behavior)}
        for index,(current,behavior) in enumerate(zip(parity_diagnostic['current_native_logprobs'],parity_diagnostic['behavior_logprobs'],strict=True))]
    files=[jobpath/name for name in ('job.json','launch.json','receipt.json','worker/result.json')]
    files += [artifact/name for name in ('manifest.json','parent_owned_v1.json','parent_admission_v1.json','parent_launch_attempt_v2.json',
        'parent_launch_return_v2.json','ready_v2.json','current_model_stat_header_witness.json','server_config.json','capacity/result.json')]
    return {'schema':'grpo31_gpu5_actor_phase_independent_readout_v1','status':('CURRENT_ACTOR_EPOCH_CAPACITY_AND_NEUTRAL_NATIVE_HEAD_ADMITTED' if strict_pass else 'ORIGINAL_NEUTRAL_NATIVE_HEAD_STRICT_DENSITY_FAILURE_RETAINED'),
        'created_utc':datetime.now(timezone.utc).isoformat(),'physical_GPU':5,'UUID':UUID,'boot_id':manifest['model_witness']['current_boot_id'],
        'original_strict_density_thresholds':{'mean_abs':.02,'max_abs':.10},'neutral_request_native_head_qualified':strict_pass,'strict_density_failure':strict_failure,'density_diagnostic':parity_diagnostic,
        'native_head_verification':density,'actor_only_binding':binding,'actual_capacity_result':result['result']['capacity'],
        'phase_wall_seconds':receipt['wall_seconds'],'timing_diagnostic_only':True,'eligible_for_real_episode_preparation':strict_pass,
        'genuine_episode_executed':False,'original_episode_binding_eligible':False,'full_cycle_admission':False,
        'optimizer_admission':False,'K6_admission':False,'quality_admission':False,'hardware_limit_proven':False,'automatic_promotion':False,
        'evidence_sha256':{str(file):sha(file) for file in files},'raw_http_view':{'path':str(transport_path),'sha256':sha(transport_path)},
        'scope':'Only one neutral original8-token request and current32k capacity on GPU5. Shared native backbone/current head, selected resident bytes and all60 identities do not establish full forward equivalence, learner gradients, a real task episode/reward, GRPO group/update/freshrestore/residentupdatedsync, throughput, training quality or a physical bound.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--job',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:print(json.dumps({'status':'DEFAULT_OFF','GPU_calls':0,'model_payload_reads':0}));return
    require(args.plan and args.job and args.output and not args.output.exists(),'Explicit new readout paths required')
    began=time.monotonic();spec=read(args.plan)
    require(spec['schema']=='grpo31_gpu5_actor_readout_preparation_v1' and spec['dispatch_admitted'] is True
        and spec['default_off'] is False and spec['job']==str(args.job.resolve()),'Explicit root CPU readout admission required')
    os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    for name,digest in spec['source_sha256'].items():require(sha(name)==digest,'Readout source changed: '+name)
    result=analyze(args.job.resolve(),spec,args.output.resolve())
    result['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'framework_imports':0,'GPU_calls':0,'model_payload_bytes_read':0}
    require(result['CPU_resources']['wall_seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Original CPU readout budget exceeded')
    require(not any(name in sys.modules for name in ('torch','transformers','vllm','numpy')),'Unexpected framework import')
    core.write(args.output,result);print(json.dumps({'status':result['status'],'CPU_resources':result['CPU_resources']}))


if __name__=='__main__':main()
