"""Retained local20 key/value sensitivity; CPU FP32, no actual policy replay."""
import argparse
from pathlib import Path
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-CPU-reference-v1')
HERE=prior.HERE;PREFIX='baseline32k-large-grpo-past-row-window20-'
def execute():
    prior.require(prior.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and prior.os.sched_getaffinity(0)=={45},'CPU45/no GPU visibility');prior.signal.alarm(60);start=prior.time.monotonic()
    pair_path=HERE/(PREFIX+'paired-readout-v1.json');pair=prior.read(pair_path)
    prior.require(pair['native_all_original_controls_reproduced'] and pair['learner_all_original_controls_reproduced']
        and pair['actual_same_past_tokens_and_positions_verified'],'Actual paired retained controls first')
    plan=dict(scope='Exact same represented local20/1431 inputs; no model/weights/rollout/gradient or causal-q qualification.',
        source=prior.ref(__file__),query_position=1431,attended_positions=[408,1432],CPU=[45],max_seconds=60,max_RSS_bytes=2**30,
        reference='Same earned FP32 stable softmax/dot equation and conditional BF16 envelope.',
        substitutions=['nativeQ_learnerK_nativeV','nativeQ_nativeK_learnerV'],
        decomposition='FP32 O_learner-O_native = (p_learner-p_native) @ V_native + p_learner @ (V_learner-V_native); includes original Q/K differences in probability term.',
        diagnostics='Top8 heads by observed O difference; top5 perkey FP32 vector contributions, native/learner probabilities, actual token and cache region. Magnitudes are descriptive, not proof of final q cause.',
        original_q_guard_changed=False,GPU_calls=0,optimizer_steps=0)
    plan_path=HERE/(PREFIX+'sensitivity-plan-v1.json')
    with plan_path.open('x')as stream:prior.json.dump(plan,stream,indent=2);stream.write('\n')
    import numpy as np
    fields={};rows={};fixture=prior.read(HERE/(PREFIX+'native-input-v1.json'))
    for side,key in [('native','native_depth'),('learner','learner_depth')]:
        descriptor=pair[key];prior.require(prior.ref(descriptor['path'])==descriptor,'Actual calibrated manifest identity')
        row=prior.read(descriptor['path'])['rows'][20]['past_rows'][1];rows[side]=row;fields[side]={}
        prior.require(row['position']==1431 and row['attended_layout']['logical_positions']==[408,1432],'Exact local20 target/window')
        for name,shape in [('Q',(32,256)),('KV',(16,1024,512)),('O',(32,256))]:
            field=row['fields']['KV_attended' if name=='KV' else name]
            prior.require(prior.ref(field['path'])['sha256']==field['sha256'],'Retained field identity')
            fields[side][name]=prior.original(np,field['path'],shape)
    a,b=fields['native'],fields['learner'];base,_,_=prior.reference(np,a['Q'],a['KV']);conditions={}
    for name,kv in [('nativeQ_learnerK_nativeV',np.concatenate((b['KV'][:,:,:256],a['KV'][:,:,256:]),axis=-1)),
        ('nativeQ_nativeK_learnerV',np.concatenate((a['KV'][:,:,:256],b['KV'][:,:,256:]),axis=-1))]:
        value,bound,_=prior.reference(np,a['Q'],kv)
        conditions[name]=dict(relative_L2_against_native_own_FP32=float(np.linalg.norm((value-base).astype('float64'))/np.linalg.norm(base.astype('float64'))),
            max_abs=float(np.max(np.abs(value-base))),substitution_not_actual_model=True)
    observed=b['O']-a['O'];order=np.argsort(np.linalg.norm(observed.astype('float64'),axis=1))[-8:][::-1];heads=[]
    for head in order:
        group=int(head)//2;probabilities=[];scores=[]
        for side in ('native','learner'):
            q=fields[side]['Q'][head];kv=fields[side]['KV'][group];logits=kv[:,:256]@q
            p=np.exp(logits-logits.max(),dtype=np.float32);p/=p.sum(dtype=np.float32)
            probabilities.append(p);scores.append(logits)
        pn,pl=probabilities;vn=a['KV'][group,:,256:];vl=b['KV'][group,:,256:]
        probability_terms=(pl-pn)[:,None]*vn;value_terms=pl[:,None]*(vl-vn)
        contributions=np.linalg.norm((probability_terms+value_terms).astype('float64'),axis=1)
        top=np.argsort(contributions)[-5:][::-1];points=[]
        for offset in top:
            position=408+int(offset);points.append(dict(position=position,token_id=fixture['prompt_token_ids'][position],
                cache_region='actual_reused_prefix'if position<1216 else'actual_fresh_target_chunk',
                native_FP32_score=float(scores[0][offset]),learner_FP32_score=float(scores[1][offset]),
                native_FP32_probability=float(pn[offset]),learner_FP32_probability=float(pl[offset]),
                combined_vector_contribution_L2=float(contributions[offset]),
                probability_term_L2=float(np.linalg.norm(probability_terms[offset].astype('float64'))),
                value_term_L2=float(np.linalg.norm(value_terms[offset].astype('float64')))))
        heads.append(dict(head=int(head),KV_head=group,observed_BF16_O_delta_L2=float(np.linalg.norm(observed[head].astype('float64'))),
            probability_term_summed_L2=float(np.linalg.norm(probability_terms.sum(axis=0).astype('float64'))),
            value_term_summed_L2=float(np.linalg.norm(value_terms.sum(axis=0).astype('float64'))),
            top_key_vector_contributions=points))
    peak=prior.peak();prior.require(peak<=2**30,'Actual CPU peak≤1GiB')
    result=dict(checked_at_UTC=prior.datetime.now(prior.timezone.utc).isoformat(),actual_CPU_seconds=prior.time.monotonic()-start,
        peak_RSS_bytes=peak,plan=prior.ref(plan_path),source=prior.ref(__file__),paired_evidence=prior.ref(pair_path),
        substitutions=conditions,largest_observed_O_heads=heads,original_q_guard_changed=False,
        own_reference_accuracy_qualified_in_conditional_scope_only=True,FP64_only_for_CPU_error_statistics=True,
        final_q_causality_qualified=False,optimizer_steps=0,complete_cycles=0,GPU_calls=0)
    path=HERE/(PREFIX+'sensitivity-readout-v1.json')
    with path.open('x')as stream:prior.json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(output=prior.ref(path),seconds=result['actual_CPU_seconds'],peak_RSS_bytes=peak)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(prior.json.dumps(execute()if args.execute else dict(default_off=True,GPU_calls=0)))
