"""Natural closed stage witnesses; no GPU, authority or changed qualification."""
import argparse
import ast
from datetime import datetime,timezone
import os
from pathlib import Path
import signal
import time
previous=__import__('baseline32k-large-grpo-depth-window-closed-readout-v2')
source=previous.revised
changes=[("PREFIX='baseline32k-large-grpo-depth-window-'","PREFIX='baseline32k-large-grpo-past-row-window20-'"),
    ('baseline32k-large-grpo-native-depth-window-v1','baseline32k-large-grpo-native-past-row-window20-v1'),
    ('baseline32k-large-grpo-learner-depth-window-v2','baseline32k-large-grpo-learner-past-row-window20-v1')]
revised=source
for before,after in changes:
    previous.previous.previous.original.require(revised.count(before)==1,'Exact actual natural job route only')
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
previous.previous.previous.original.require(inverse==source,'Whole original readout source inverse; math/current controls unchanged')
namespace=dict(__name__='private_past_row_closed_reader',__file__=__file__)
exec(compile(ast.parse(revised),__file__+':closed_original_current_windows','exec'),namespace)
require,read,ref=namespace['require'],namespace['read'],namespace['ref']
HERE,PREFIX,NATIVE,LEARNER=namespace['HERE'],namespace['PREFIX'],namespace['NATIVE'],namespace['LEARNER']
original_native=namespace['native_readout'];original_paired=namespace['paired_readout']
def stages(value,side,fixture):
    for row in value['rows']:
        index=row['index'];D,KV=(512,4) if index%6==5 else (256,16)
        require([item['position'] for item in row['past_rows']]==[1430,1431],'Complete exact original two past tokens')
        for item in row['past_rows']:
            position=item['position'];shapes=dict(Q=[32,D],KV_current=[KV,2*D],O=[32,D])
            if index==20 and position==1431:shapes['KV_attended']=[16,1024,512]
            token=item['expected_token_id'] if side=='native' else item['actual_segment_token_id']
            require(token==fixture['prompt_token_ids'][position] and set(item['fields'])==set(shapes),
                'Actual same represented prefix token and mathematical stage fields')
            if side=='native':
                B=32 if index%6==5 else 16
                require(item['query_row']==position-1216 and item['block_tokens']==B
                    and item['actual_offset']==position%B and item['actual_slot']==item['actual_block']*B+position%B,
                    'Recorded actual physical slot/logical position agreement')
            else:require(item['full_learner_tokens']==1646,'Original full1646 learner at every past stage')
            if index==20 and position==1431:
                layout=item['attended_layout']
                require(layout['logical_positions']==[408,1432] and layout['attended_positions']==1024
                    and layout['masked_future_or_physical_padding_values_copied']==0,
                    'Exactly1024 defined local20 keys408..1431, no future/padding')
            for name,field in item['fields'].items():
                require(field['shape']==shapes[name] and field['dtype']=='BF16' and field['byte_order']=='little'
                    and Path(field['path']).stat().st_size==field['bytes']
                    and ref(field['path'])['sha256']==field['sha256'],'Actual defined BF16 stage bytes/source hashes')
def native_readout():
    result,value=original_native()
    if value is None:return result,None
    fixture=read(HERE/(PREFIX+'native-input-v1.json'));stages(value,'native',fixture)
    calibration_path=NATIVE/'worker/native-past-row-stage-calibration.json';calibration=read(calibration_path)
    identity=read(NATIVE/'worker/native-past-row-token-identity.json')
    require(calibration['all60_original_current_and_windows_reproduced'] and calibration['all60_past_rows_complete']
        and identity['actual_model_input_identity_checked'] and identity['actual_absolute_positions']==[1430,1431]
        and identity['actual_model_input_token_ids']==[fixture['prompt_token_ids'][1430],fixture['prompt_token_ids'][1431]]
        and identity['actual_computed_tokens']==1216 and identity['actual_scheduled_tokens']==394,
        'Actual model input tokens/absolute positions and complete original native controls before learner')
    local_path=NATIVE/'worker/native-window20-calibration.json';local=read(local_path)
    require(local['every_earned_all60_past_row_control_reproduced'] and local['complete_defined_attended_window'],
        'Earned native past stages and originalq/current controls reproduce before fullL20window attribution')
    result.update(native_window20_calibration=ref(local_path),native_past_row_calibration=ref(calibration_path),actual_model_token_identity=identity,
        native_actual_past_rows_complete=True,past_stage_positions=[1430,1431],past_stage_layers=60)
    return result,value
namespace['native_readout']=native_readout
def paired_readout():
    result=original_paired()
    native=read(result['native_depth']['path']);learner=read(result['learner_depth']['path'])
    fixture=read(HERE/(PREFIX+'native-input-v1.json'));stages(learner,'learner',fixture)
    rows=[];largest=[]
    for a,b in zip(native['rows'],learner['rows']):
        for an,bn in zip(a['past_rows'],b['past_rows']):
            comparisons=[]
            for field in an['fields']:
                metric=namespace['prior'].compare(an['fields'][field],bn['fields'][field])
                comparisons.append([field,metric['relative_L2_against_learner'],metric['max_abs_error'],
                    metric['native_and_learner_exact'],metric['elements'],metric['elements_with_lattice_distance_at_most']['1']])
                largest.append(dict(layer=a['index'],position=an['position'],field=field,
                    relative_L2_against_learner=metric['relative_L2_against_learner'],max_abs_error=metric['max_abs_error']))
            rows.append(dict(layer=a['index'],position=an['position'],token_id=an['expected_token_id'],comparisons=comparisons))
    result.update(actual_same_past_tokens_and_positions_verified=True,past_stage_comparisons=rows,
        largest_past_stage_differences=sorted(largest,key=lambda row:row['relative_L2_against_learner'] or 0,reverse=True)[:12],
        attribution_scope='Same actual past tokens/absolute positions/live cache mapping; native394 vs learner1646 remains. Operand divergence locates stages, not final q causality or training quality.')
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',choices=('native','paired'));args=parser.parse_args()
    if not args.closed:print('{"default_off":true,"GPU_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no GPU visibility');signal.alarm(60);start=time.monotonic()
        result=native_readout()[0] if args.closed=='native' else paired_readout()
        peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
        require(peak<=2**30,'CPU readout≤1GiB')
        result.update(checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_CPU_seconds=time.monotonic()-start,
            current_process_peak_RSS_bytes=peak,source=ref(__file__),original_math_changed=False,
            backward_steps=0,optimizer_steps=0,complete_cycles=0,MFU=None,numerical_qualified=False,training_quality_qualified=False)
        require(len(namespace['prior'].json.dumps(result))<128*2**10,'Compact120-stage scalar readout≤128KiB')
        path=HERE/(PREFIX+args.closed+'-readout-v1.json')
        with path.open('x')as stream:namespace['prior'].json.dump(result,stream,indent=2);stream.write('\n')
        print(namespace['prior'].json.dumps(dict(passed=True,output=ref(path),seconds=result['actual_CPU_seconds'])))
