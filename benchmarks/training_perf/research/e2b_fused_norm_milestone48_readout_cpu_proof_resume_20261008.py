"""Synthetic48 admission/schedule/Adam/boundary proof; no new pilot outcomes."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import e2b_fused_norm_milestone48_readout_resume_20261008 as r

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46, 47})
    output = HERE / 'e2b-fused-norm-milestone48-readout-resume-20261008-cpu-proof-v1.json'
    if output.exists():
        raise ValueError('Create-only proof')
    checks = []
    def passed(name, action):
        action(); checks.append({'name': name, 'pass': True})
    def rejected(name, action):
        try:
            action()
        except (ValueError, KeyError, IndexError, TypeError):
            checks.append({'name': name, 'pass': True}); return
        raise AssertionError('Invalid synthetic fixture accepted: ' + name)
    builder = HERE / 'e2b-compact-pointer-sft-readout-resume-20261008-cpu-proof-v1.py'
    tree = ast.parse(builder.read_text())
    boundary = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'passed')
    ns = {'__file__': str(builder)}
    exec(compile(ast.Module(body=tree.body[:boundary], type_ignores=[]), 'frozen-synthetic-builder-prefix', 'exec'), ns)
    old = copy.deepcopy(ns['item'])
    for rank in old['result']['per_rank']:
        for row in rank['rows']:
            row.update(useful_linear_head_lora_ple_flops=10**12,
                algorithmic_attention_forward_and_backward_flops_estimate=row['useful_model_training_flops_estimate']-10**12)
    old_read, old_archive, old_norm_archive = r.stats.read, r.joint.archived, r.norm.archived
    old_equal = r.joint.equal_files
    old_tensor, old_hashes, old_sha = r.joint.tensor_file, r.norm.tensor_payload_hashes, r.stats.sha
    template = old_read(HERE / 'e2b-fused-norm-sft-readout-resume-20261008-preparation-v1.json')
    prespec = {'jobs': {}, 'preparations': {}, 'manifests': {}, 'admitted_plans': {}, 'admitted_plan_sha256': {},
        'admitted_metadata': {}, 'admitted_hold_reason': {}, 'numerical_results': template['numerical_results'],
        'component_timing_contract': template['component_timing_contract'],
        'previous_norm_admission': {'path': str(HERE/'e2b-fused-norm-sft-readout-resume-20261008-result-v1.json'),
            'sha256': '13aeacbb01242f8af8fc009ccaf7312c6bc2c2f3ecc6da7a703c14b967e16653'},
        'reuse_policy': {'no_new_component_timing_claim': True, 'earned_component_timing': template['component_timing_admission']}}
    plans, items, references, runtime = {}, {}, {}, {}
    for arm in ('native', 'fused'):
        pp = HERE / f'e2b-fused-norm-milestone48-resume-20261008-{arm}-preparation-v2.json'
        ap = HERE / f'e2b-fused-norm-milestone48-resume-20261008-{arm}-admitted-plan-v3.json'
        mp = HERE / f'e2b-fused-norm-milestone48-resume-20261008-{arm}-manifest-v3.json'
        prep, plan, manifest = [old_read(path) for path in (pp, ap, mp)]; plans[arm] = plan
        reference = copy.deepcopy(old)
        if arm == 'fused':
            for rank in reference['result']['per_rank']:
                for row in rank['rows']:
                    row.update(global_loss_contribution=.501, gradient_sha256='3'*64)
            for row in reference['result']['aggregate']:
                row['loss'] = 3.006
        references[arm] = reference
        item = copy.deepcopy(reference); path = Path('/synthetic') / manifest['label']; item.update(path=path, job=manifest)
        result = item['result']; result['measurement_scope']['measured_batch_indices'] = list(range(6))*8
        for rank, value in enumerate(result['per_rank']):
            original = value['rows']; value['rows'] = [original[0]]
            for repetition in range(1, 49):
                row = copy.deepcopy(original[(repetition-1)%6+1]); row.update(repetition=repetition, optimizer_step=repetition)
                value['rows'].append(row)
            value['measured_loop_energy'].update(seconds=80.+rank*.1, joules=1000., per_gpu_joules={plan['uuids'][rank]:1000.})
        original = result['aggregate']; result['aggregate'] = []
        for repetition in range(1, 49):
            row = copy.deepcopy(original[(repetition-1)%6]); row['repetition'] = repetition; result['aggregate'].append(row)
        seconds = 80.5
        result['measured_loop'].update(updates=48, seconds=seconds, joules=6000., input_tokens=r.INPUT_TOKENS,
            target_tokens=r.TARGET_TOKENS, input_tokens_per_second=r.INPUT_TOKENS/seconds,
            target_tokens_per_second=r.TARGET_TOKENS/seconds, useful_model_training_flops_estimate_total=r.WORK,
            mean_update_seconds=seconds/48, estimated_useful_tflops=r.WORK/seconds/1e12,
            estimated_mfu_pct_of_nominal_dense_bf16=r.WORK/seconds/(1124.1e12)*100)
        result['heldout_quality'] = {'initial': {}, 'update48': {}}; item['quality'] = result['heldout_quality']
        command = [v.replace('{output}', str(path/'worker')) for v in manifest['command']]
        item['launch'] = {'gpus': list(range(6)), 'source_sha256': manifest['source_sha256'], 'command': command,
            'cores': list(range(26)), 'environment': {'CUDA_VISIBLE_DEVICES': ','.join(plan['uuids'])}, 'uuids': plan['uuids']}
        item['receipt'] = {'exit_code': 0, 'reason': 'completed', 'timed_out': False, 'label': manifest['label'],
            'gpus': list(range(6)), 'wall_seconds': 100., 'command': command}
        items[arm] = item
        prespec['jobs'][arm] = str(path); prespec['preparations'][arm] = {'path': str(pp), 'sha256': old_sha(pp)}
        prespec['manifests'][arm] = {'path': str(mp), 'sha256': old_sha(mp)}
        prespec['admitted_plans'][arm] = str(ap); digest = old_sha(ap); prespec['admitted_plan_sha256'][arm] = digest
        prespec['admitted_metadata'][arm] = {key: copy.deepcopy(plan[key]) for key in set(plan)-set(prep)}
        prespec['admitted_hold_reason'][arm] = plan['hold_reason']
        for key in ('protocol', 'quality_policy', 'target_policy', 'component_timing_admission'):
            prespec[key] = plan[key]
        argv = r.joint.original_arguments(item, plan)
        for rank in range(6):
            active = rank in (2,3,4); lengths = {row['input_tokens'] for row in result['per_rank'][rank]['rows']}
            shared = {'rank': rank, 'completed': True, 'plan_sha256': digest, 'actual_original_SFT_argv': argv}
            runtime[str(path/f'worker/pointer-product-runtime-rank{rank}.json')] = {**shared, 'arm': 'pointer',
                'QK_calls': 28*98 if active else 0, 'dP_calls': 28*49 if active else 0,
                'live_layouts': [{'operation':op,'tokens':t,'operand_stride':[256,2048,1]} for op in ('QK','dP') for t in lengths] if active else []}
            runtime[str(path/f'worker/compact-runtime-rank{rank}.json')] = {**shared, 'arm': 'compact',
                'backward_calls':28*49 if active else 0,'live_layouts':[{'tokens':t,'query_stride':[8*t*256,256,2048,1],
                    'incoming_stride':[8*t*256,2048,256,1]} for t in lengths] if active else []}
            runtime[str(path/f'worker/compact-pointer-runtime-rank{rank}.json')] = {'schema':'e2b_compact_pointer_composition_runtime_v1',
                'rank':rank,'arm':'compact','completed':True,'plan_sha256':digest,'entry_source_sha256':r.joint.ENTRY_SHA,
                'original_SFT_delegations':1,'original_SFT_source_forks':0,'pointer_products_enabled_in_both_arms':True,
                'compact_backward_enabled':True,'automatic_promotion':False}
            calls = {'native_unsupported':1,'native_no_grad':1,
                **{'forward_'+key:1 for key in ('1536_scale1','256_scale1','512_scale1','256_scale0')},
                'backward_1536_scale1':176*49,'backward_256_scale1':41*49,'backward_512_scale1':10*49,'backward_256_scale0':12*49}
            runtime[str(path/f'worker/fused-norm-runtime-rank{rank}.json')] = {'schema':'e2b_fused_norm_SFT_runtime_v1',
                'rank':rank,'completed':True,'norm_arm':arm,'plan_sha256':digest,'entry_sha256':r.norm.ENTRY_SHA,
                'kernel_sha256':plan['source_sha256'][plan['norm_kernel']],'candidate_active':arm=='fused',
                'calls':calls if arm=='fused' else {},'original_norm_method_restored':True,'original_composition_delegations':1,
                'original_SFT_source_forks':0,'heldout_no_grad_uses_original_norm':True,'unscaled512_uses_original_norm':True,'automatic_promotion':False}
    def archive(item, path):
        arm = 'fused' if item['path'].name == items['fused']['path'].name else 'native'; plan = plans[arm]
        if path == prespec['admitted_plans'][arm]:return plan, prespec['admitted_plan_sha256'][arm]
        if path == plan['root_source_admission']:return {}, plan['root_source_admission_sha256']
        if path == prespec['previous_norm_admission']['path']:
            return {'schema':'e2b_fused_norm_SFT_pilot_readout_v1','norm_training_quality_pilot_supported':True,
                'automatic_promotion':False,'original_strict_compact_numerical_qualified':False,
                'runtime_witnesses':{'fused':{'component_timing_admission':prespec['reuse_policy']['earned_component_timing'],
                    'norm':[{'rank':rank,'completed':True,'norm_arm':'fused','candidate_active':True,
                        'entry_sha256':r.norm.ENTRY_SHA,'kernel_sha256':plan['source_sha256'][plan['norm_kernel']]} for rank in range(6)]}}},prespec['previous_norm_admission']['sha256']
        if path == r.argument(plan['sft_arguments'],'inputs'):return ns['fixture'],plan['source_sha256'][path]
        if path == str(r.ROOT/'models/gemma-4-E2B-it/config.json'):return ns['config'],plan['source_sha256'][path]
        for arch,identity in (('sm89',(2,[8,9])),('sm120',(1,[12,0]))):
            if path == str(HERE/f'e2b-norm-fp64-readout-resume-20261008-{arch}-result-v1.json'):
                return {'schema':'e2b_norm_fp64_accuracy_readout_v1','GPU_physical_id':identity[0],'GPU_capability':identity[1],
                    **{key:True for key in ('native_qualified','candidate_qualified','both_arms_all_initial_and_supplementary_gates_pass','eligible_for_component_timing')},
                    'candidate_kernel_sha256':plan['source_sha256'][plan['norm_kernel']],'automatic_promotion':False,'training_quality_evidence':False},prespec['numerical_results'][arch]['sha256']
        raise KeyError(path)
    r.stats.read = lambda path:copy.deepcopy(runtime[str(path)]) if str(path) in runtime else old_read(path)
    r.joint.archived = r.norm.archived = archive
    r.joint.equal_files = lambda a,b:{'reference_sha256':'a'*64,'new_sha256':'a'*64,'bytes':200,'bytes_equal':True}
    try:
        for arm in ('native','fused'):
            passed('complete_'+arm+'_actual_source_contract_synthetic48admit', lambda arm=arm:r.admit(items[arm],arm,prespec))
            passed('own_first6_while_crossarm_floats_differ_'+arm, lambda arm=arm:r.first_six(references[arm],items[arm]))
        for name,mutate in (
            ('wrong_batch_after_cycle1',lambda x:x['result']['per_rank'][2]['rows'][7].update(batch_index=6)),
            ('reset_optimizer_on_cycle2',lambda x:x['result']['per_rank'][0]['rows'][7].update(optimizer_step=1)),
            ('missing_update48',lambda x:x['result']['per_rank'][5]['rows'].pop()),
            ('global_world_changed',lambda x:x['result'].update(world_size=48)),
            ('six_update_FLOP_ledger',lambda x:x['result']['measured_loop'].update(useful_model_training_flops_estimate_total=2530043430322176)),
            ('wrong_target_tokens',lambda x:x['result']['measured_loop'].update(target_tokens=4679))):
            bad=copy.deepcopy(items['fused']);mutate(bad);rejected(name,lambda bad=bad:r.verify_training(bad,plans['fused']))
        bad=copy.deepcopy(items['fused']);bad['result']['per_rank'][0]['rows'][6]['gradient_sha256']='f'*64
        rejected('own_update6_gradient_hash_drift',lambda:r.first_six(references['fused'],bad))
        key=str(items['fused']['path']/'worker/pointer-product-runtime-rank2.json');runtime[key]['QK_calls']=28*14
        rejected('legacy_six_pass_pointer_count',lambda:r.admit(items['fused'],'fused',prespec));runtime[key]['QK_calls']=28*98
        key=str(items['fused']['path']/'worker/fused-norm-runtime-rank2.json');runtime[key]['calls']['backward_256_scale1']-=1
        rejected('missing_norm_VJP',lambda:r.admit(items['fused'],'fused',prespec));runtime[key]['calls']['backward_256_scale1']+=1
        bad=copy.deepcopy(items['fused']);bad['receipt']['wall_seconds']=241.
        rejected('240second_arm_cap',lambda:r.admit(bad,'fused',prespec))
        # New Adam48 gate uses synthetic metadata/header providers only. The
        # unchanged finite streaming parser is already proved by frozen helpers.
        expected=r.joint.expected_adapters(ns['config']['text_config']);names=list(expected)
        full={name:{'dtype':'BF16','shape':shape} for name,shape in expected.items()};state={};meta={'format':'sft_local_adapter_adam_state_v1','world_size':6,'parameter_names':names,'full_adapter_file':'adapters.full.safetensors','tensors':{}}
        for i,name in enumerate(names):
            for label in ('parameter','step','exp_avg','exp_avg_sq'):
                namekey=f'parameter_{i}' if label=='parameter' else f'optimizer_{i}_{label}';shape=[] if label=='step' else expected[name];dtype='F32' if label=='step' else 'BF16'
                state[namekey]={'dtype':dtype,'shape':shape};meta['tensors'][namekey]={'parameter_name':name,'global_shape':shape,'local_shape':shape,
                    'distributed':False,'dtype':'torch.float32' if label=='step' else 'torch.bfloat16',**({} if label=='parameter' else {'optimizer_key':label})}
        steps={f'optimizer_{i}_step':48. for i in range(100)}
        for rank in range(6):runtime[str(items['fused']['path']/f'worker/rank{rank}.training-state.json')]={**meta,'rank':rank}
        r.joint.tensor_file=lambda path:(full,{}) if path.name=='adapters.full.safetensors' else (state,steps) if '.training-state.' in path.name else ({f'parameter_{i}':full[name] for i,name in enumerate(names)}, {})
        r.norm.tensor_payload_hashes=lambda path,header:{key:'a'*64 for key in header}
        r.stats.sha=lambda path:'b'*64 if str(path).startswith('/synthetic/') else old_sha(path)
        passed('all6rank400Adam_step48_local_adapters_bind_full100',lambda:r.state_inventory(items['fused'],expected))
        steps['optimizer_4_step']=6.
        rejected('Adam_step6_rejected_at48',lambda:r.state_inventory(items['fused'],expected))
        steps['optimizer_4_step']=48.
        original_population=r.quality.population
        try:
            r.quality.population=lambda *args:{'delta_nats_per_token':.01,'repo_bootstrap':{'upper95_nats_per_token':.009},'supported':True}
            passed('strict_margin_boundary_rejects_old_inclusive_true',lambda:r.require(r.strict_population([],[],'boundary')['milestone_strict_point_and_upper95_below_margin'] is False,'Strict boundary changed'))
        finally:r.quality.population=original_population
    finally:
        r.stats.read,r.joint.archived,r.norm.archived=old_read,old_archive,old_norm_archive
        r.joint.equal_files,r.joint.tensor_file,r.norm.tensor_payload_hashes,r.stats.sha=old_equal,old_tensor,old_hashes,old_sha
    with tempfile.TemporaryDirectory(prefix='norm48-reader-off-') as directory:
        destination=Path(directory)/'never';child=subprocess.run([sys.executable,str(HERE/'e2b_fused_norm_milestone48_readout_resume_20261008.py'),
            '--plan','/does-not-exist','--output',str(destination)],capture_output=True,text=True,check=True,timeout=10)
        passed('defaultoff_no_future_payload_framework_GPU_output',lambda:r.require(json.loads(child.stdout)['payload_reads']==0 and not destination.exists(),'Defaultoff failed'))
    passed('stdlib_no_framework',lambda:r.require('torch' not in sys.modules and 'numpy' not in sys.modules,'Framework imported'))
    report={'schema':'e2b_norm_milestone48_readout_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'reader_sha256':old_sha(Path(r.__file__)),'proof_source_sha256':old_sha(Path(__file__)),'source_derived_helper_proofs':r.DERIVATIONS,
        'actual_future48_outcomes_states_tensors_read':False,'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),
            'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':[]},
        'limits':'Fake source archives/runtime/result and metadata providers for changed48 semantics only; unchanged large tensor finite parser reused from retained proof. No actual future trajectory, quality, numerical errors or tensors.'}
    with output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'sha256':old_sha(output),'resources':report['CPU_resources']}))


if __name__=='__main__':main()
