"""Tiny prospective ACTOR-only validator/strict-verifier/parser source proof."""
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

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_actor_gpu5_readout_resume_20261008 as r


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejected(name,fn):
        try:fn()
        except (ValueError,KeyError):checks.append(name);return
        raise AssertionError(name)
    verify,gate,validator,node,diagnostics=r.actor_only_verifier()
    inverse=copy.deepcopy(validator)
    for item in ast.walk(inverse):
        if isinstance(item,ast.For) and ast.unparse(item.iter)=="('acting',)":
            item.iter=ast.Tuple(elts=[ast.Constant('acting'),ast.Constant('summary')],ctx=ast.Load())
    original=next(item for item in ast.parse((r.core.ADAPTERS/'single5090_native_policy_geometry_v1.py').read_text()).body
        if isinstance(item,ast.FunctionDef) and item.name=='validate_binding')
    check('one_scope_loop_inverse_AST_exact',ast.dump(inverse)==ast.dump(original))
    inverse=copy.deepcopy(node)
    replacements=0
    for index,item in enumerate(inverse.body):
        if ast.unparse(item)=='original = provided_original':
            inverse.body[index]=ast.parse('import single5090_native_policy_verify_v1 as original').body[0];replacements+=1
    original=next(item for item in r.core._tree.body if isinstance(item,ast.FunctionDef) and item.name=='verify_call')
    check('one_private_namespace_inverse_AST_exact',replacements==1 and ast.dump(inverse)==ast.dump(original))
    original_module=sys.modules['single5090_native_policy_verify_v1']
    provided=verify.__globals__['provided_original'];base=provided._verify_base
    check('original_native_V2_nonce_helper_preserved',base.__globals__['activation_nonce'] is original_module._verify_base.__globals__['activation_nonce'])
    check('original_selected_token_and_resident_code_preserved',base.__code__ is original_module._verify_base.__code__)
    check('original_module_not_mutated',original_module.geometry.validate_binding is not gate
        and original_module._verify_base.__globals__['capture'].validate_binding is not gate)
    artifact=r.core.LAB/'experiments'/'RESUMHEADPP1SYNTHETIC'
    binding={'schema_version':2,'root_authorized_once':True,'native_policy_geometry':copy.deepcopy(original_module.geometry.GEOMETRY),
        'scope':'ACTOR_PHASE_ONLY_NOT_AN_EPISODE_OR_GROUP_BINDING','original_episode_binding_eligible':False,
        'acting':{'artifact_root':str(artifact),'base_url':'http://127.0.0.1:8055/v1','owner_path':str(artifact/'parent_owned_v1.json'),
            'unit':'grpo-lab-synthetic.service','native_capture_required':True,'workers':[{'pp_rank':0,'pid':123}]},
        'policy':{'version':'base','alias':r.core.MODEL.name,'checkpoint':'original-checkpoint'}}
    check('ACTOR_only_without_fabricated_SUMMARY_passes',gate(binding)==binding and 'summary' not in binding)
    rejected('original_full_episode_validator_still_requires_SUMMARY',lambda:original_module.geometry.validate_binding(binding))
    for key,value in [('schema_version',1),('root_authorized_once',False)]:
        item=copy.deepcopy(binding);item[key]=value;rejected('reject_'+key,lambda:gate(item))
    item=copy.deepcopy(binding);item['native_policy_geometry']['tensor_parallel_size']=6;rejected('reject_TP6',lambda:gate(item))
    item=copy.deepcopy(binding);item['acting']['workers'][0]['pp_rank']=2;rejected('reject_PP3_head_rank',lambda:gate(item))
    item=copy.deepcopy(binding);item['acting']['workers'].append(dict(item['acting']['workers'][0]));rejected('reject_multiple_workers',lambda:gate(item))
    item=copy.deepcopy(binding);item['acting']['base_url']='http://remote.example:8055/v1';rejected('reject_nonloopback',lambda:gate(item))
    item=copy.deepcopy(binding);item['policy']['alias']='updated';rejected('reject_BASE_alias_substitution',lambda:gate(item))
    # This observer delegates exact original parity math. It stores diagnostics;
    # it has no thresholds, rounding, refit or altered selected-token inputs.
    parity=base.__globals__['source'].parity
    value=parity([-.5,-.6],[-.5,-.6]);check('original_strict_pass_and_recording',value['strict_selected_actions_pass'] is True and diagnostics['metrics']==value)
    value=parity([-.03]*10,[0.]*10);check('original_mean_gate_failure_retained',value['strict_selected_actions_pass'] is False and value['max_abs']<.1)
    value=parity([-.11]+[0.]*9,[0.]*10);check('original_max_gate_failure_retained',value['strict_selected_actions_pass'] is False and value['mean_abs']<.02)
    value=parity([-.1]+[0.]*9,[0.]*10);check('original_inclusive_max_boundary_not_refitted',value['strict_selected_actions_pass'] is True)
    check('thresholds_unchanged_mean002_max010',value['thresholds_unchanged']=={'mean_abs':.02,'max_abs':.1})
    rejected('missing_selected_action_rejected',lambda:parity([-.5],[]))
    rejected('nonfinite_selected_density_rejected',lambda:parity([float('inf')],[0.]))
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'uncreated'
        run=subprocess.run([sys.executable,str(r.__file__),'--output',str(path)],text=True,capture_output=True,check=True,timeout=5)
        check('actual_default_off_no_output_no_payload',json.loads(run.stdout)['model_payload_reads']==0 and not path.exists())
    check('no_framework_loaded',not any(name in sys.modules for name in ('torch','numpy','transformers','vllm')))
    result={'schema':'grpo31_gpu5_actor_readout_CPU_proof_v1','status':'PASS','checks':len(checks),'passed_checks':checks,
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'GPU_calls':0,'framework_imports':0,'actual_future_payload_reads':0,
        'coverage_limit':'Inverse exact AST/private binding, source/math/nonce preservation and focused scope/density/default-off tests. Full archive/lifecycle/large numeric-ledger parser is source-reviewed, not exercised with a complete synthetic archive; no future outcomes read.'}
    r.core.write(output,result);print(json.dumps({'checks':len(checks),'wall_seconds':result['wall_seconds'],'peak_RSS_bytes':result['peak_RSS_bytes']}))


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    main(Path(sys.argv[1]))
