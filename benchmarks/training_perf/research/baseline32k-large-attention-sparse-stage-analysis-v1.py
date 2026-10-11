"""CPU-only decomposition of earned native sparse stages; existing gates stay held."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
PREP=HERE/'baseline32k-large-attention-sparse-stage-analysis-PREP-v1.json'


def compact(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>2**20:raise ValueError('Compact metadata only')
    raw=path.read_bytes()
    return json.loads(raw),dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest())


def run(destination):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.sched_getaffinity(0)!={44}:
        raise ValueError('Authorized isolated CPU44 only')
    plan,plan_ref=compact(PREP)
    documents={}
    for name,item in plan['evidence'].items():
        document,actual=compact(item['path'])
        if actual!=item:raise ValueError('Exact earned compact evidence')
        documents[name]=document
    helper_path=Path(plan['source_helper']['path'])
    if hashlib.sha256(helper_path.read_bytes()).hexdigest()!=plan['source_helper']['sha256']:
        raise ValueError('Unchanged sparse arithmetic helper')
    spec=importlib.util.spec_from_file_location('_sparse_stage_math',helper_path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    import numpy as np
    start=time.monotonic();u=2**-53;tiny=np.finfo('float64').tiny
    packet=documents['original_packet'];audit=documents['prior_CPU_audit'];manifest=documents['stage_manifest']
    readout=documents['stage_readout']
    if (not readout['closed'] or readout['actual_queue_exit_code']!=0 or not readout['capture_complete'] or
            manifest['native_calls_completed']!=dict(FW=1,VJP=1) or manifest['payload']!=readout['payload'] or
            manifest['fixture_receipt']['metadata']!=packet['fixture_metadata']):
        raise ValueError('Actual closed native diagnostic and unchanged represented fixture')
    original=helper.Sparse(packet['fixture_records'][0]['tensors']['payload'],
        packet['fixture_stable_stat'][packet['fixture_records'][0]['tensors']['payload']['path']],np)
    stage_path=Path(manifest['payload']['path']);stage_stat=plan['stage_payload_stable_stat']
    if helper.stat(stage_path)!=stage_stat or stage_stat[2]!=manifest['payload']['bytes']:
        raise ValueError('Stage output unchanged after complete reader SHA check')
    metadata=packet['fixture_metadata']
    if metadata['window'] is not None or metadata['scaling']!=1 or metadata['mask_length']!=1924:
        raise ValueError('Exact causal represented input contract')
    strides=dict(Q=[31522816,512,16384,1],K=[3940352,512,2048,1],V=[3940352,512,2048,1],gO=[31522816,16384,512,1])
    if any(metadata['tensors'][n]['stride']!=s or metadata['tensors'][n]['dtype']!='torch.bfloat16' for n,s in strides.items()):
        raise ValueError('Original GPU layout witness; serialized logical slices')
    stage_bytes=0;cache={}
    def captured(field):
        nonlocal stage_bytes
        dtype=field['dtype'];size=2 if dtype=='torch.bfloat16' else 4
        if dtype not in ('torch.bfloat16','torch.float32') or field['bytes']!=math.prod(field['shape'])*size:
            raise ValueError('Captured represented dtype and shape')
        if stage_bytes+field['bytes']>2**20:raise ValueError('Sparse stage reads only; no retained full KV output read')
        with stage_path.open('rb') as handle:
            handle.seek(field['offset']);raw=handle.read(field['bytes'])
        if len(raw)!=field['bytes'] or hashlib.sha256(raw).hexdigest()!=field['sha256']:
            raise ValueError('Exact represented captured field')
        stage_bytes+=len(raw)
        if size==2:value=(np.frombuffer(raw,dtype='<u2').astype('uint32')<<16).view('float32').astype('float64')
        else:value=np.frombuffer(raw,dtype='<f4').astype('float64')
        if not np.isfinite(value).all():raise ValueError('Finite captured stages')
        return value.reshape(field['shape'])
    def operands(head,position):
        if time.monotonic()-start>55:raise TimeoutError('Bounded new stage analysis')
        kv=head//8
        if kv not in cache:
            cache[kv]=tuple(original.values(n,kv*1924*512,1924*512,[1,4,1924,512],'BF16').reshape(1924,512) for n in ('K','V'))
        k,v=(a[:position+1] for a in cache[kv])
        q=original.values('Q',(head*1924+position)*512,512,[1,32,1924,512],'BF16')
        scores=k@q
        bound=helper.gamma(512,u)*(np.abs(k)@np.abs(q))
        p=helper.probabilities(np,scores)
        return k,v,scores,p,float(bound.max())
    def stages(row):
        fields={name:captured(value) for name,value in row['tensors'].items()}
        n=row['position']+1
        if row['key_start']!=0 or row['query_scale']!=1 or row['window'] is not None:
            raise ValueError('Same full causal prefix')
        if fields['probability'].shape!=fields['logits'].shape or np.count_nonzero(fields['probability'][n:]):
            raise ValueError('Actual future key probabilities are exactly masked zero')
        return fields,n
    y_by={(r['head'],r['position']):r for r in audit['Y_coordinates']}
    g_by={r['flat_row']:r for r in audit['gQ_rows']}
    ys=[];gs=[]
    for row in manifest['rows']:
        head,position=row['head'],row['position'];fields,n=stages(row)
        k,v,scores,p_ideal,score_uncertainty=operands(head,position)
        p=fields['probability'][:n];logits=fields['logits'][:n]
        p_logits=helper.probabilities(np,logits)
        common=dict(head=head,position=position,allowed_keys=n,
            captured_logit_max_absolute_error_vs_CPU64=float(np.max(np.abs(logits-scores))),
            CPU64_score_max_uncertainty_bound=score_uncertainty,
            captured_probability_L1_error_vs_CPU64=float(np.abs(p-p_ideal).sum()),
            actual_softmax_L1_error_on_captured_logits=float(np.abs(p-p_logits).sum()),
            captured_probability_sum=float(p.sum()),future_probability_exact_zero=True)
        if row['phase']=='forward':
            prior=y_by[(head,position)];col=prior['column'];vc=v[:,col]
            high,low=fields['probability_high'][:n],fields['probability_low'][:n]
            expected_high=helper.bf16(np,p)
            expected_low=helper.bf16(np,p.astype('float32').astype('float64')-expected_high)
            if not np.array_equal(high,expected_high) or not np.array_equal(low,expected_low):
                raise ValueError('Actual original probability dual-plane RN contract')
            ideal=prior['CPU64_ideal'];via_logits=float(p_logits@vc);via_p=float(p@vc);via_split=float((high+low)@vc)
            native=float(fields['native_Y'][col]);rounded=float(helper.bf16(np,via_split))
            ys.append(dict(**common,column=col,original_absolute_limit=prior['limit'],prior_CPU64_ideal=ideal,
                prior_CPU64_uncertainty_bound=prior['CPU64_uncertainty_bound'],retained_FP32_reference=prior['reference'],
                current_native=native,previous_native=prior['observed'],native_repeat_delta=native-prior['observed'],
                signed_stage_contributions=dict(logit_error=via_logits-ideal,softmax_error=via_p-via_logits,
                    probability_dual_split=via_split-via_p,contraction_and_output_rounding=native-via_split),
                CPU64_contraction_of_actual_split=via_split,CPU_BF16_round_of_actual_split=rounded,
                actual_output_minus_CPU_BF16_split=native-rounded,
                probability_pack_absolute_contraction_bound=float(np.abs((high+low-p)*vc).sum()),
                native_failure_persists=abs(native-ideal)-prior['CPU64_uncertainty_bound']>prior['limit']))
        elif row['phase']=='backward':
            prior=g_by[head*1924+position]
            incoming=original.values('gO',(position*32+head)*512,512,[1,1924,32,512],'BF16')
            dp_ideal=v@incoming;dp=fields['dP'][:n];delta=float(fields['delta'][0])
            high,low=fields['dS_high'][:n],fields['dS_low'][:n]
            ds_fp32=(p.astype('float32')*(dp.astype('float32')-np.float32(delta))).astype('float64')
            expected_high=helper.bf16(np,ds_fp32)
            expected_low=helper.bf16(np,ds_fp32-expected_high)
            if not np.array_equal(high,expected_high) or not np.array_equal(low,expected_low):
                raise ValueError('Actual native separate sub.rn/mul.rn and dual-plane RN contract')
            dp_delta=float(p@dp_ideal);actual_dp_delta=float(p@dp)
            ds_probability=p*(dp_ideal-dp_delta)
            ds_dp=p*(dp-actual_dp_delta);ds_delta=p*(dp-delta)
            selected=[]
            for item in prior['selected_outliers']:
                col=item['column'];kc=k[:,col];ideal=item['CPU64_ideal']
                values=[ideal,float(ds_probability@kc),float(ds_dp@kc),float(ds_delta@kc),
                    float(ds_fp32@kc),float((high+low)@kc),float(fields['native_gQ'][col])]
                names=['probability_error','dP_GEMM_error','delta_reduction_error','pointwise_FP32_rounding',
                    'dS_dual_split','contraction_and_output_rounding']
                selected.append(dict(column=col,original_absolute_limit=item['limit'],prior_CPU64_ideal=ideal,
                    prior_CPU64_uncertainty_bound=item['CPU64_uncertainty_bound'],retained_FP32_reference=item['reference'],
                    current_native=values[-1],previous_native=item['observed'],native_repeat_delta=values[-1]-item['observed'],
                    signed_stage_contributions={name:b-a for name,a,b in zip(names,values,values[1:])},
                    CPU64_contraction_of_actual_split=values[-2],CPU_BF16_round_of_actual_split=float(helper.bf16(np,values[-2])),
                    actual_output_minus_CPU_BF16_split=values[-1]-float(helper.bf16(np,values[-2])),
                    native_failure_persists=abs(values[-1]-ideal)-item['CPU64_uncertainty_bound']>item['limit']))
            gs.append(dict(**common,flat_row=head*1924+position,selected_outliers=selected,
                actual_dP_max_absolute_error=float(np.max(np.abs(dp-dp_ideal))),
                actual_dP_FP64_dot_uncertainty_bound=float((helper.gamma(512,u)*(np.abs(v)@np.abs(incoming))).max()),
                captured_delta=delta,CPU64_reduction_of_actual_P_dP=actual_dp_delta,
                signed_delta_reduction_error=delta-actual_dp_delta,
                delta_reduction_gamma_FP32_absolute_bound=helper.gamma(n,2**-24)*float(np.abs(p*dp).sum()),
                actual_pointwise_and_pack_contract_exact=True))
        else:raise ValueError('Actual retained native phase')
    original.close()
    if helper.stat(stage_path)!=stage_stat:raise ValueError('Captured output stat unchanged throughout sparse read')
    if len(ys)!=15 or len(gs)!=8:raise ValueError('Complete requested sparse rows only')
    result=dict(schema='baseline32k_native_sparse_stage_analysis_v1',PREP=plan_ref,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),wall_seconds=time.monotonic()-start,
        sparse_original_bytes=original.bytes,sparse_stage_bytes=stage_bytes,Y_coordinates=ys,gQ_rows=gs,
        uncertainty_contract=plan['uncertainty_contract'],GPU_calls=0,framework_imports=0,
        reference_payload_reads=0,full_payload_rehash=False,full_model_load=False,
        numerical_qualified=False,training_quality_qualified=False,timing_qualified=False,useful_MFU=None,
        native_fused_gKV_direct_delta=None,
        scope='Sparse native stage decomposition. Earlier ideal coordinate values and original gates are reused; CPU64 stage contractions are diagnostic, not a new full oracle or training qualification.')
    if not destination.is_absolute() or destination.parent!=HERE:raise ValueError('New compact local result only')
    raw=json.dumps(result,indent=2,allow_nan=False,default=lambda value:value.item())+'\n'
    if len(raw.encode())>32*2**20:raise ValueError('Output cap')
    with destination.open('x') as handle:handle.write(raw)
    summary=dict(path=str(destination),wall_seconds=result['wall_seconds'],sparse_bytes=original.bytes+stage_bytes,
        Y_rows=len(ys),gQ_rows=len(gs),numerical_qualified=False)
    print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
    else:run(args.output)
