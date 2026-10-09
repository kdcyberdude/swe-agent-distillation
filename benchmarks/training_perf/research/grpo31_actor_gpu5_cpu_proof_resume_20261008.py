"""Small stdlib proof of source seams, bounded resources and exact cleanup."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo31_actor_gpu5_core_resume_20261008 as core
import grpo31_actor_gpu5_service_resume_20261008 as actor
import grpo31_actor_gpu5_phase_resume_20261008 as phase


def main(output):
    started = time.monotonic(); checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)
    def rejected(name, function):
        try: function()
        except (ValueError, RuntimeError, AssertionError): checks.append(name); return
        raise AssertionError('Accepted: ' + name)
    original = ast.parse(core.ORIGINAL_PATH.read_text())
    inverse = copy.deepcopy(core._tree)
    reverse = {value: key for key, value in core._constants.items()}
    for node in ast.walk(inverse):
        if isinstance(node, ast.Constant) and node.value in reverse: node.value = reverse[node.value]
    for index, node in enumerate(inverse.body):
        if isinstance(node, ast.FunctionDef) and node.name in core._edits:
            text = ast.unparse(node)
            for old, new in core._edits[node.name].items():
                check('core_inverse_seam_' + node.name, text.count(new) == 1)
                text = text.replace(new, old, 1)
            inverse.body[index] = ast.parse(text).body[0]
    check('core_all_math_and_checks_inverse_AST_exact', ast.dump(inverse) == ast.dump(original))
    original = ast.parse(actor.ORIGINAL_PATH.read_text())
    original.body = [node for node in original.body if not isinstance(node, ast.If)]
    inverse = copy.deepcopy(actor._tree)
    for node in ast.walk(inverse):
        if isinstance(node, ast.Import) and len(node.names) == 1 and node.names[0].name == 'grpo31_actor_gpu5_core_resume_20261008':
            node.names[0].name = 'grpo31_current_diagnostic_v1'
        if isinstance(node, ast.Constant):
            node.value = {'grpo31_actor_gpu5_site_resume_20261008': 'grpo31_current_diagnostic_site_v1',
                840: 4500, 520: 3000, 35: 180}.get(node.value, node.value)
        if isinstance(node, ast.keyword) and node.arg == 'timeout_stop_seconds': node.value = ast.Constant(90)
    for index, node in enumerate(inverse.body):
        if not isinstance(node, ast.FunctionDef): continue
        text = ast.unparse(node)
        text = text.replace("indices = [5] if role == 'actor' else [2, 3, 4]", "indices = [0] if role == 'actor' else [2, 3, 4]")
        text = text.replace("row['physical_gpu_index'] == 5", "row['physical_gpu_index'] == 0")
        parsed = ast.parse(text).body[0]
        if node.name == 'request':
            parsed.body = [n for n in parsed.body if not (
                isinstance(n, ast.With) and any(name in ast.unparse(n) for name in ('request-body.raw.json', 'response-body.raw.json'))
                or isinstance(n, ast.Expr) and ast.unparse(n).startswith('transport.update(raw_request_body_sha256='))]
        inverse.body[index] = parsed
    check('service_all_recipe_math_and_checks_inverse_AST_exact', ast.dump(inverse) == ast.dump(original))
    template = core.read(phase.TEMPLATE)
    check('current_boot_fresh', template['model_witness']['current_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    check('metadata_only_model_identity', template['model_witness']['payload_bytes_read'] == 0 and not template['model_witness']['full_payload_rehashed'])
    check('one_physical_GPU5', template['resource_request']['physical_gpu_indices'] == [5])
    check('recipe_exact_original_argv', template['actor_argv'] == core.recipe('actor', template['id'], 8055))
    check('native_PP1_TP1_32768', all(template['actor_argv'][template['actor_argv'].index(key)+1] == value for key, value in (
        ('--pipeline-parallel-size', '1'), ('--tensor-parallel-size', '1'), ('--max-model-len', '32768'), ('--logprobs-mode', 'raw_logprobs'))))
    check('original_840_service_20_stop_8CPU_64GiB', all(template['resource_request'][key] == value for key, value in (
        ('timeout_seconds',840), ('timeout_stop_seconds',20), ('cpu_threads',8), ('host_ram_peak_gib_estimate',64))))
    check('create_only_unadmitted_template', template['root_authorized_once'] is False and not Path(template['resource_request']['artifact_root']).exists())
    check('diagnostic_no_optimizer_or_density_promotion', template['optimizer_admission'] is False and template['strict_native_density_qualified'] is False)
    # Exercise actual preflight function with a tiny in-memory fake manifest.
    fn = next(node for node in core._tree.body if isinstance(node, ast.FunctionDef) and node.name == 'preflight')
    baseline = copy.deepcopy(template); baseline['root_authorized_once'] = True
    packet = core.read(core.PLAN)
    objects = {str(core.PLAN): packet, str(Path(template['resource_request']['artifact_root'])/'manifest.json'): baseline,
               str(core.LAB/'inventory/hardware.json'): core.read(core.LAB/'inventory/hardware.json')}
    ns = dict(core.__dict__)
    ns['read'] = lambda path: objects[str(path)]
    digests = {str(core.ROOT / name): digest for name, digest in baseline['source_sha256'].items()}
    digests[str(core.PLAN)] = baseline['current_diagnostic_packet']['sha256']
    ns['sha'] = lambda path: digests[str(path)]
    ns['model_witness'] = lambda *args: template['model_witness']
    exec(compile(ast.Module(body=[copy.deepcopy(fn)], type_ignores=[]), '<synthetic-preflight>', 'exec'), ns)
    path = Path(template['resource_request']['artifact_root'])/'manifest.json'
    check('synthetic_original_preflight_accepts_admitted_GPU5', ns['preflight'](path) == baseline)
    cases = [('root_authorized_once',False), ('policy_version','updated'), ('actor_manifest_kind','other'),
        ('GPU_input_layout','gpu_only'), ('optimizer_admission',True)]
    for key, value in cases:
        changed = copy.deepcopy(baseline); changed[key] = value; objects[str(path)] = changed
        rejected('preflight_reject_' + key, lambda: ns['preflight'](path))
    for key, value in [('physical_gpu_indices',[0]), ('timeout_seconds',900), ('docker_slots',1),
                       ('cpu_threads',7), ('host_ram_peak_gib_estimate',63), ('per_gpu_reserve_gib',1), ('gpu_uuids',['wrong'])]:
        changed = copy.deepcopy(baseline); changed['resource_request'][key] = value; objects[str(path)] = changed
        rejected('preflight_reject_resource_' + key, lambda: ns['preflight'](path))
    changed = copy.deepcopy(baseline); changed['actor_argv'][changed['actor_argv'].index('--tensor-parallel-size')+1] = '6'
    objects[str(path)] = changed; rejected('preflight_reject_TP6', lambda: ns['preflight'](path))
    changed = copy.deepcopy(baseline); changed['model_witness']['current_boot_id'] = 'old'
    objects[str(path)] = changed; rejected('preflight_reject_stale_boot', lambda: ns['preflight'](path))
    objects[str(path)] = baseline
    argv = phase.service_argv(template, list(range(8)))
    check('hard_child_systemd_properties', all(value in argv for value in ('--property=RuntimeMaxSec=840',
        '--property=TimeoutStopSec=20','--property=KillMode=control-group','--property=Restart=no',
        '--property=CPUQuota=800%','--property=MemoryMax=68719476736','--property=MemorySwapMax=0',
        '--property=AllowedCPUs=0,1,2,3,4,5,6,7')))
    with tempfile.TemporaryDirectory() as temporary:
        manifest = copy.deepcopy(template); manifest['resource_request']['artifact_root'] = temporary
        owner = dict(unit=template['unit'],invocation_id='a'*32,main_pid=123,main_start_ticks=456,control_group='/owned',allowed_cmdlines=[['exact']])
        killed=[]
        class Ops:
            def show(self, unit): return {'ActiveState':'active'}
            def terminate_exact_pid(self,pid,ticks): killed.append((pid,ticks))
        fake=SimpleNamespace(Ops=Ops, identity=lambda *args,**kwargs: dict(owner), terminal_owned=lambda *args: {'state':'inactive'})
        value=phase.cleanup(fake,owner,manifest,time.monotonic()+1)
        check('cleanup_signals_only_exact_epoch', killed == [(123,456)] and value['terminal']['state']=='inactive')
        killed.clear(); fake.identity=lambda *args,**kwargs: dict(owner,main_start_ticks=457)
        rejected('cleanup_rejects_changed_epoch',lambda:phase.cleanup(fake,owner,manifest,time.monotonic()+1))
        check('changed_epoch_no_signal',killed == [])
        response={'id':'test','model':core.MODEL.name,'prompt_token_ids':[2,3], 'usage':{'prompt_tokens':2,'completion_tokens':1},
            'choices':[{'token_ids':[4],'logprobs':{'content':[{'logprob':-.5}]}}]}
        tmp=Path(temporary); core.write(tmp/'request.json',phase.short_body());core.write(tmp/'response.json',response)
        check('raw_short_same_request_finite_bound',phase.raw_short_gate(tmp,manifest)['output_tokens']==1)
        response['choices'][0]['logprobs']['content'][0]['logprob']=1
        (tmp/'response.json').unlink();core.write(tmp/'response.json',response)
        rejected('raw_short_rejects_positive_logprob',lambda:phase.raw_short_gate(tmp,manifest))
        before=sorted(tmp.iterdir())
        run=subprocess.run([sys.executable,str(phase.__file__),'--output',str(tmp/'uncreated')],capture_output=True,text=True,check=True,timeout=5)
        check('actual_default_off_no_output',json.loads(run.stdout)['service_launches']==0 and not (tmp/'uncreated').exists() and sorted(tmp.iterdir())==before)
    check('no_framework_loaded',not any(name in sys.modules for name in ('torch','transformers','vllm','numpy')))
    check('original_later_episode_objective',packet['original_task_objective_preserved_for_later_phase']['episode_timeout_seconds']==1800
        and packet['original_task_objective_preserved_for_later_phase']['max_steps']==60)
    result=dict(schema='grpo31_actor_gpu5_cpu_proof_v1',status='PASS',checks=len(checks),passed_checks=checks,
        wall_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_affinity=sorted(os.sched_getaffinity(0)),framework_imports=0,GPU_calls=0,service_launches=0,
        model_payload_bytes_read=0,source_seams={'core':core.SEAMS,'service':actor.SEAMS},
        coverage_limit='Synthetic authority/cleanup/resource tests plus inverse full AST; no live service, memory fit, lease descriptor, native density or task/learner runtime is established.')
    core.write(output,result);print(json.dumps({'checks':len(checks),'wall_seconds':result['wall_seconds'],'peak_RSS_bytes':result['peak_RSS_bytes']}))


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    if len(sys.argv)!=2:raise SystemExit('One new CPU proof output required')
    main(Path(sys.argv[1]))
