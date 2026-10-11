"""Stream an earned trace; locate layers by original autograd sequence joins."""
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-sft-backward-profile-v6'
TRACE=JOB/'worker/rank2.trace.json'
READOUT=HERE/'baseline32k-small-sft-profile-readout-v1.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import ijson
    began=time.monotonic();initial=TRACE.stat();baseline=json.loads(READOUT.read_text())
    assert initial.st_size==baseline['trace_bytes']
    digest=hashlib.sha256();bytes_read=0
    class Stream:
        def __init__(self,file):self.file=file
        def read(self,n=-1):
            nonlocal bytes_read
            value=self.file.read(n);digest.update(value);bytes_read+=len(value);return value
    forward=[];backward=[];outer=[];engines=[];kernels=[];events=0
    with TRACE.open('rb') as file:
        for event in ijson.items(Stream(file),'traceEvents.item'):
            events+=1;name=event.get('name','');category=event.get('cat','')
            if category=='kernel' and name.startswith(('fmha_cutlassF','fmha_cutlassB')):kernels.append(event)
            elif category=='cpu_op':
                if name=='aten::_efficient_attention_forward':forward.append(event)
                elif name=='aten::_efficient_attention_backward':backward.append(event)
                elif name=='aten::_scaled_dot_product_efficient_attention':outer.append(event)
                elif name=='autograd::engine::evaluate_function: ScaledDotProductEfficientAttentionBackward0':engines.append(event)
    final=TRACE.stat()
    assert all(getattr(final,k)==getattr(initial,k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns'))
    assert digest.hexdigest()==baseline['trace_sha256']
    forward.sort(key=lambda e:e['ts']);backward.sort(key=lambda e:e['ts'])
    outer.sort(key=lambda e:e['ts']);engines.sort(key=lambda e:e['ts'])
    assert len(forward)==len(outer)==70 and len(backward)==len(engines)==35 and len(kernels)==105
    def contains(parent,child):
        return parent['pid']==child['pid'] and parent['tid']==child['tid'] and parent['ts']<=child['ts']<parent['ts']+parent['dur']
    # Parent operator sequence identifies the original autograd node, even
    # though the checkpoint replay has a fresh forward sequence number.
    original_sequences={outer[i]['args']['Sequence number']:i for i in range(35)}
    assert len(original_sequences)==35
    backward_layers=[original_sequences[e['args']['Sequence number']] for e in engines]
    assert backward_layers==list(reversed(range(35)))
    assert all(contains(parent,child) for parent,child in zip(outer,forward))
    assert all(contains(parent,child) for parent,child in zip(engines,backward))
    cpu_order=sorted([('F',e) for e in forward]+[('B',e) for e in backward],key=lambda pair:pair[1]['ts'])
    expected=['F']*35+['F','B']*35
    assert [phase for phase,event in cpu_order]==expected
    # One unique launch per native CPU dispatch, joined by exact External id.
    by_id={e['args']['External id']:e for e in kernels};assert len(by_id)==105
    assert set(by_id)=={e['args']['External id'] for e in forward+backward}
    gpu_order=sorted(kernels,key=lambda e:e['ts'])
    assert ['F' if e['name'].startswith('fmha_cutlassF') else 'B' for e in gpu_order]==expected
    assert {e['args']['device'] for e in kernels}=={2} and len({e['args']['stream'] for e in kernels})==1
    config_path=ROOT/'models/gemma-4-E2B-it/config.json';config=json.loads(config_path.read_text())['text_config']
    result_path=JOB/'worker/result.json';result=json.loads(result_path.read_text())
    assert result['model_config_sha256']==sha(config_path) and len(config['layer_types'])==35
    assert config['layer_types'].count('sliding_attention')==28 and config['head_dim']==256 and config['global_head_dim']==512
    records=[];phase_totals={}
    for index,event in enumerate(forward):
        phase='initial_forward' if index<35 else 'checkpoint_replay'
        layer=index if index<35 else backward_layers[index-35]
        records.append((phase,layer,event))
    records += [('backward',layer,event) for layer,event in zip(backward_layers,backward)]
    points=[]
    for phase,layer,event in records:
        kernel=by_id[event['args']['External id']];args=kernel['args']
        kind='local' if config['layer_types'][layer]=='sliding_attention' else 'global'
        duration=float(kernel['dur'])/1e6
        key=phase+'.'+kind;phase_totals.setdefault(key,dict(count=0,seconds=0.0))
        phase_totals[key]['count']+=1;phase_totals[key]['seconds']+=duration
        points.append(dict(phase=phase,source_joined_layer=layer,kind=kind,
            dimension=256 if kind=='local' else 512,kernel_seconds=duration,
            CPU_external_id=event['args']['External id'],GPU_correlation=args['correlation'],
            GPU_ts_us=float(kernel['ts']),grid=args['grid'],block=args['block'],
            registers_per_thread=args['registers per thread'],shared_memory_bytes=args['shared memory']))
    totals={kind:sum(v['seconds'] for k,v in phase_totals.items() if k.endswith('.'+kind)) for kind in ('local','global')}
    assert abs(sum(totals.values())-sum(baseline['groups'][k]['duration_seconds'] for k in ('attention_forward','attention_backward')))<1e-6
    receipt_path=JOB/'receipt.json';receipt=json.loads(receipt_path.read_text())
    assert receipt['exit_code']==0 and receipt['finished_utc']
    value=dict(schema='baseline32k_small_attention_profile_source_sequence_localization_v1',passed=True,
        trace=dict(path=str(TRACE),sha256=digest.hexdigest(),bytes=bytes_read,events=events,
            stable_stat=[initial.st_dev,initial.st_ino,initial.st_size,initial.st_mtime_ns,initial.st_ctime_ns]),
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),READOUT,config_path,result_path,receipt_path)},
        evidence='Exact CPU outer/native nesting, original autograd sequence joins, one-to-one native ExternalId/GPU launches and identical GPU/CPU F35+(FB)35 order. Layer type/dimension assignment additionally uses source-proven35 sequential Gemma4 decoder layers and exact retained config hash.',
        actual_recorded_input_shapes=False,source_layer_iteration_assumption_explicit=True,
        original_forward_count=35,checkpoint_replay_count=35,backward_count=35,
        original_backward_layer_order=backward_layers,phase_kind_totals=phase_totals,
        local_global_attention_seconds=totals,local_fraction_of_attention_duration_sum=totals['local']/sum(totals.values()),
        attention_duration_sum_seconds=sum(totals.values()),device_kernel_union_seconds=baseline['device_kernel_union_seconds'],
        attributed_points=points,grid_or_shared_memory_alone_identifies_dimension=False,
        kernel_names='One genericF32x128gmem/k65536 and one genericB128x64/k65536 family; same names do not identify actual D256 vsD512.',
        occupancy_scope='Trace reports estimated occupancy0/SMEM because its generic device-limit estimate is inconsistent with successful opt-in shared memory. This is not measured achieved occupancy or proof of no work.',
        scope=baseline['scope'],post_window_remaining_attention_unknown=True,
        whole_model_speedup=None,hardware_limit_proved=False,CPU=44,framework_imports=0,GPU_calls=0,
        seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    path=HERE/'baseline32k-small-sft-window-attention-profile-localization-v1.json'
    with path.open('x') as file:json.dump(value,file,indent=2);file.write('\n')
    print(json.dumps(dict(passed=True,phase_kind_totals=phase_totals,seconds=value['seconds'],peak_RSS_bytes=value['peak_RSS_bytes'])))


if __name__=='__main__':main()
