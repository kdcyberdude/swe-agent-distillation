"""Closed passive depth witnesses only; no model, GPU, authority or qualification."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import signal
import time
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-readout-v1')
require,read,ref,closed=prior.require,prior.read,prior.ref,prior.closed
HERE,ROOT,JOBS=prior.HERE,prior.ROOT,prior.JOBS
PREFIX='baseline32k-large-grpo-depth-sweep-'
NATIVE=JOBS/'baseline32k-large-grpo-native-depth-sweep-v1'
LEARNER=JOBS/'baseline32k-large-grpo-learner-depth-sweep-v1'
def witness(job,leaf,restored):
    path=job/'worker'/leaf;value=read(path)
    require(value[restored] and not value['unknown']
        and [row['index'] for row in value['rows']]==list(range(60)),
        'All60 complete defined rows and original methods/binding restored')
    for row in value['rows']:
        index=row['index'];D,KV=(512,4) if index%6==5 else (256,16)
        shapes={'Q':[32,D],'KV_current':[KV,2*D],'O':[32,D]}
        if index==5:shapes['KV_attended']=[4,1610,1024]
        require(row['position']==1609 and row['D']==D and row['KV']==KV
            and set(row['fields'])==set(shapes),'Actual per-layer mathematical dimensions and selected position')
        for name,item in row['fields'].items():
            require(item['shape']==shapes[name] and item['dtype']=='BF16' and item['byte_order']=='little'
                and Path(item['path']).stat().st_size==item['bytes']
                and ref(item['path'])['sha256']==item['sha256'],'Retained BF16 operand bytes match published witness')
        if index==5:
            layout=row['attended_layout']
            require(layout['logical_positions']==[0,1610] and layout['attended_positions']==1610
                and layout['masked_future_or_physical_padding_values_copied']==0,
                'Only actual first-global1610 attended positions; no physical padding/future credit')
    return value,ref(path)
def native_readout():
    receipt=closed(NATIVE)
    result=dict(native_receipt=ref(NATIVE/'receipt.json'),native_exit=receipt['exit_code'],
        native_complete=False,paired_learner_pending=True)
    if receipt['exit_code']!=0 or receipt['timed_out']:
        result['failure']='Native arm failed; no layer attribution or learner readiness.'
        for leaf in ('native-depth-sweep.json','native-depth-sweep-calibration.json','native-KV-calibration.json','result.json'):
            path=NATIVE/'worker'/leaf
            if path.exists():result[leaf]=ref(path)
        return result,None
    calibration_path=NATIVE/'worker/native-depth-sweep-calibration.json'
    calibration=read(calibration_path);base=calibration['native_BODY5_q_sampler_hidden_cache_calibration']
    require(calibration['complete_depth_sweep'] and calibration['layer0_Q_O_matches_original']
        and base['layer_attribution_admitted'] and all(base[key] for key in (
            'native_control_q_reproduced','actual_initial_cache_hits_match_control',
            'native_final_hidden_matches_control','native_postsoftcap_sampler_matches_control')),
        'Original q/sampler/finalhidden/cache/layer0 controls precede depth attribution')
    value,descriptor=witness(NATIVE,'native-depth-sweep.json','original_methods_restored')
    result.update(native_complete=True,native_calibration=ref(calibration_path),native_depth=descriptor,
        native_q_control_abs_error=base['native_control_q_abs_error'],native_initial_cache_hits=base['actual_initial_cache_hits'],
        native_live_query_rows=394,prediction_position=1609,layers=60,
        local_D256_layers=50,global_D512_layers=10,first_global_all_key_positions=[0,1610],
        global_physical_K512_V512_layout=value['rows'][5]['attended_layout'],
        native_all_original_controls_reproduced=True)
    return result,value
def paired_readout():
    result,native=native_readout();require(native is not None,'Calibrated native arm required before paired attribution')
    receipt=closed(LEARNER);result.update(learner_receipt=ref(LEARNER/'receipt.json'),learner_exit=receipt['exit_code'])
    require(not receipt['timed_out'],'Natural learner closure before correspondence')
    reports=[read(LEARNER/f'worker/rank{rank}.learner-first-layer-calibration.json') for rank in range(6)]
    require(all(item['learner_observer_calibrated'] and item['original_control6_q_reproduced']
        and item['final_hidden_matches_original'] for item in reports),'All6 original learner q/finalhidden controls')
    learner,descriptor=witness(LEARNER,'rank1.learner-depth-sweep.json','original_backend_restored')
    require(all(row['full_learner_tokens']==1646 for row in learner['rows']),'Original full1646 learner; no shortened replay')
    parity=[read(LEARNER/f'worker/rank{rank}.parity.json') for rank in range(6)]
    rejected=[rank for rank,item in enumerate(parity) if not item['local_selected_call_parity_passed']]
    require(all(item['mean_limit']==.02 and item['max_limit']==.10 for item in parity),'Original q tolerances preserved')
    columns=['field','relative_L2_against_learner','max_abs_error','exact_elements','elements','within_1_BF16_lattice_step']
    rows=[];largest=[];global_outliers=None
    for a,b in zip(native['rows'],learner['rows']):
        comparisons=[]
        for field in a['fields']:
            metric=prior.compare(a['fields'][field],b['fields'][field])
            comparisons.append([field,metric['relative_L2_against_learner'],metric['max_abs_error'],
                metric['native_and_learner_exact'],metric['elements'],metric['elements_with_lattice_distance_at_most']['1']])
            largest.append(dict(layer=a['index'],field=field,relative_L2_against_learner=metric['relative_L2_against_learner']))
            if field=='KV_attended':global_outliers=metric['largest_absolute_differences']
        rows.append(dict(layer=a['index'],D=a['D'],KV_heads=a['KV'],comparisons=comparisons))
    result.update(paired_learner_pending=False,learner_depth=descriptor,learner_all_original_controls_reproduced=True,
        learner_full_row_tokens=1646,native394_vs_learner1646_projection_shape_distinction=True,
        original_q_rejected_ranks=rejected,comparison_columns=columns,layer_comparisons=rows,
        largest_relative_differences=sorted(largest,key=lambda row:row['relative_L2_against_learner'] or 0,reverse=True)[:6],
        first_global_attended_KV_largest_absolute_differences=global_outliers,
        attribution_scope='Same causal position, calibrated implementations; operand differences locate seams but do not establish the cause of the final q gap.')
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',choices=('native','paired'));args=parser.parse_args()
    if not args.closed:print('{"default_off":true,"GPU_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 only/no GPU visibility')
        signal.alarm(60);start=time.monotonic()
        result=native_readout()[0] if args.closed=='native' else paired_readout()
        peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
        require(peak<=2**30,'Bounded1GiB actual process high-water memory')
        result.update(checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_CPU_seconds=time.monotonic()-start,
            current_process_peak_RSS_bytes=peak,source=ref(__file__),original_math_changed=False,
            backward_steps=0,optimizer_steps=0,complete_cycles=0,MFU=None,numerical_qualified=False,training_quality_qualified=False)
        output=HERE/(PREFIX+args.closed+'-readout-v1.json')
        require(len(prior.json.dumps(result))<64*2**10,'Compact depth scalar readout≤64KiB')
        with output.open('x') as stream:prior.json.dump(result,stream,indent=2);stream.write('\n')
        print(prior.json.dumps(dict(passed=True,output=ref(output),seconds=result['actual_CPU_seconds'])))
