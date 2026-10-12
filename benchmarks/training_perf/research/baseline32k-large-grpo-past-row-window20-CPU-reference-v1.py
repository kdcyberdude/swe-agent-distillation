"""Own-input local20/1431 FP32 attention references; no model/GPU or q change."""
import argparse
import copy
from pathlib import Path
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-CPU-reference-v1')
HERE=prior.HERE;PREFIX='baseline32k-large-grpo-past-row-window20-'
PLAN=copy.deepcopy(prior.PLAN)
PLAN.update(prediction_position=1431,query_position=1431,original_final_q_prediction_position=1609,attended_positions=[408,1432],layer_indices=[20],original_all60_current_control_reproduction_required=True,
    source_scope='Exact earned layer0 FP32 equation/conditional envelope on newly captured same-shape local20/1431 inputs. No model/policy counterfactual or gradient qualification.',
    softmax_profile='Same FP32 equation perhead: retain three largest key scores/probabilities, score gap and actual original positions408..1431 to inspect sensitivity. No extra model evaluation.')
def profiles(np,Q,KV):
    rows=[]
    for head in range(32):
        scores=KV[head//2,:,:256]@Q[head]
        order=np.argsort(scores)[-3:][::-1]
        p=np.exp(scores-scores.max(),dtype=np.float32);p/=p.sum(dtype=np.float32)
        rows.append(dict(head=head,top_two_score_gap=float(scores[order[0]]-scores[order[1]]),
            largest_keys=[dict(position=408+int(index),FP32_score=float(scores[index]),FP32_probability=float(p[index])) for index in order]))
    return rows
def execute():
    prior.require(prior.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and prior.os.sched_getaffinity(0)=={45},'CPU45/no GPU visibility')
    prior.signal.alarm(60);start=prior.time.monotonic()
    pair_path=HERE/(PREFIX+'paired-readout-v1.json');pair=prior.read(pair_path)
    prior.require(pair['native_all_original_controls_reproduced'] and pair['learner_all_original_controls_reproduced']
        and pair['native_all60_current_fields_reproduced'] and pair['learner_all60_current_fields_reproduced']
        and pair['learner_full_row_tokens']==1646 and pair['native_live_query_rows']==394,
        'Both actual paired q/hidden/cache/current controls before operation reference')
    plan_path=HERE/(PREFIX+'CPU-reference-plan-v1.json')
    with plan_path.open('x') as stream:prior.json.dump(PLAN,stream,indent=2);stream.write('\n')
    import numpy as np
    manifests={}
    for side,key in (('native','native_depth'),('learner','learner_depth')):
        descriptor=pair[key];prior.require(prior.ref(descriptor['path'])==descriptor,'Closed calibrated depth manifest identity')
        manifests[side]=prior.read(descriptor['path'])
    layers={}
    for index in (20,):
        fields={};identities={}
        for side in ('native','learner'):
            layer=manifests[side]['rows'][index];row=layer['past_rows'][1]
            prior.require(layer['index']==index and layer['D']==256 and layer['KV']==16 and row['position']==1431
                and row['attended_layout']['logical_positions']==[408,1432],'Actual matching local1024/GQA2 causal position')
            fields[side]={};identities[side]={}
            for name,shape in (('Q',(32,256)),('KV_attended',(16,1024,512)),('O',(32,256))):
                item=row['fields'][name];prior.require(item['shape']==list(shape)
                    and prior.ref(item['path'])['sha256']==item['sha256'],'Same represented BF16 operand shape/hash')
                fields[side]['KV' if name=='KV_attended' else name]=prior.original(np,item['path'],shape)
                identities[side][name]=prior.ref(item['path'])
        conditions={};values={}
        for q,kv in (('native','native'),('learner','learner'),('native','learner'),('learner','native')):
            name=q+'Q_'+kv+'KV';value,bound,entropy=prior.reference(np,fields[q]['Q'],fields[kv]['KV']);values[name]=value
            path=HERE/(PREFIX+f'layer{index}-'+name+'-v1.FP32.bin');data=value.astype('<f4').tobytes()
            with path.open('xb') as stream:stream.write(data)
            conditions[name]=dict(reference=prior.ref(path),shape=[32,256],dtype='FP32',bytes=len(data),entropy_by_head=entropy,
                matching_native_O=prior.summary(np,fields['native']['O'],value,bound),
                matching_learner_O=prior.summary(np,fields['learner']['O'],value,bound),
                retained_input_attention_profile=profiles(np,fields[q]['Q'],fields[kv]['KV']),
                own_input_reference=q==kv,input_substitution_is_not_actual_model_or_policy_replay=q!=kv)
        baseline=values['nativeQ_nativeKV'];denominator=float(np.linalg.norm(baseline.astype('float64')))
        substitutions={key:dict(relative_L2_to_native_own_reference=float(np.linalg.norm((value-baseline).astype('float64'))/denominator),
            max_abs_to_native_own_reference=float(np.abs(value-baseline).max())) for key,value in values.items()}
        layers[str(index)]=dict(represented_fields=identities,conditions=conditions,input_substitution_changes=substitutions)
    result=dict(checked_at_UTC=prior.datetime.now(prior.timezone.utc).isoformat(),plan=prior.ref(plan_path),source=prior.ref(__file__),
        unchanged_reference_source=prior.ref(prior.__file__),paired_evidence=prior.ref(pair_path),
        actual_seconds=prior.time.monotonic()-start,peak_RSS_bytes=prior.peak(),layers=layers,
        actual_operation_reference_only=True,FP64_only_for_CPU_error_statistics=True,
        no_original_learner_q_rejection_relaxed=True,backward_steps=0,optimizer_steps=0,
        full_model_or_gradient_or_quality_or_causal_q_qualification=False)
    prior.require(result['peak_RSS_bytes']<=2**30,'CPU≤1GiB process high-water')
    path=HERE/(PREFIX+'CPU-reference-readout-v1.json')
    with path.open('x') as stream:prior.json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(readout=prior.ref(path),seconds=result['actual_seconds'],peak_RSS_bytes=result['peak_RSS_bytes'])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(prior.json.dumps(execute() if args.execute else dict(default_off=True,GPU_calls=0)))
