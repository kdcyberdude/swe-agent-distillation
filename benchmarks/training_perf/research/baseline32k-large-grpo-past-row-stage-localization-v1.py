"""Closed two-past-token K/V split; CPU statistics, no model or policy change."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];PREFIX='baseline32k-large-grpo-past-row-stage-'
def require(value,message):
    if not value:raise ValueError(message)
def ref(path):
    with Path(path).open('rb')as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(Path(path).resolve()),sha256=digest)
def read(path):return json.loads(Path(path).read_text())
def execute():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 only/no GPU visibility');signal.alarm(60);start=time.monotonic()
    pair_path=HERE/(PREFIX+'paired-readout-v1.json');pair=read(pair_path)
    require(pair['actual_same_past_tokens_and_positions_verified'] and pair['native_all_original_controls_reproduced']
        and pair['learner_all_original_controls_reproduced'],'Actual unchanged original controls and two past token identities')
    native=read(pair['native_depth']['path']);learner=read(pair['learner_depth']['path'])
    old_path=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-learner-depth-window-v2/worker/rank1.learner-depth-sweep.json'
    old=read(old_path)
    require(all(row['fields'][field]['sha256']==previous['fields'][field]['sha256']
        for row,previous in zip(learner['rows'],old['rows'])for field in row['fields']),
        'Every existing learner current/global/local fullwindow field reproduces originalwindow2')
    config_path=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json';config=read(config_path)['text_config']
    require(config['num_hidden_layers']==60 and config['num_kv_shared_layers']==0
        and config['layer_types'][20]=='sliding_attention' and config['sliding_window']==1024,
        'Actual original local20 producer; no configured sharedKV target')
    import numpy as np
    rows=[]
    for a,b in zip(native['rows'],learner['rows']):
        if a['index']>25:break
        D=256 if a['index']%6!=5 else 512
        for an,bn in zip(a['past_rows'],b['past_rows']):
            arrays=[]
            for row in (an,bn):
                item=row['fields']['KV_current'];require(ref(item['path'])['sha256']==item['sha256'],'Actual retained stage identity')
                arrays.append((np.frombuffer(Path(item['path']).read_bytes(),dtype='<u2').astype('<u4')<<16).view('<f4').reshape(item['shape']))
            stats={}
            for name,section in [('K',slice(0,D)),('V',slice(D,2*D))]:
                x,y=[value[:,section]for value in arrays];delta=x.astype('float64')-y.astype('float64')
                absolute=np.abs(delta);head,dimension=np.unravel_index(np.argmax(absolute),absolute.shape)
                stats[name]=dict(relative_L2_against_learner=float(np.sqrt(np.sum(delta**2)/np.sum(y.astype('float64')**2))),
                    max_abs=float(absolute[head,dimension]),max_head=int(head),max_dimension=int(dimension),
                    native_at_max=float(x[head,dimension]),learner_at_max=float(y[head,dimension]))
            rows.append(dict(layer=a['index'],position=an['position'],token_id=an['expected_token_id'],K_V=stats))
    selected=[row for row in pair['past_stage_comparisons']if row['layer']in (18,19,20,21,22,24,25)]
    peak=int(next(line.split()[1]for line in Path('/proc/self/status').read_text().splitlines()if line.startswith('VmHWM:')))*1024
    require(peak<=512*2**20,'Actual CPU peak≤512MiB')
    value=dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_CPU_seconds=time.monotonic()-start,
        peak_RSS_bytes=peak,paired_evidence=ref(pair_path),source=ref(__file__),
        every_previous_learner_current_and_attended_window_field_reproduced=True,previous_control=ref(old_path),
        selected_Q_KV_O_comparisons=selected,K_V_split_layers0_through25=rows,
        producer_source=dict(config=ref(config_path),layer=20,layer_type='sliding_attention',first_shared_layer=60,
            native_kv_sharing_target_guard='Actual original observer requires target None; current source/config has0 shared layers.',
            mathematical_D=256,Q_heads=32,KV_heads=16,scale=1,window=1024,KVcache_dtype='BF16',
            full1431_attended_positions_required=[408,1432],existing1609_window_positions=[586,1610],
            existing1609_window_cannot_replace_missing178earlier_keys=True),
        interpretation='Observed first large1431 attention amplification atlocal20; predecessor1430 remains much closer. Small currentQ/KV error does not bound all1024 attendedKV. Kernel accuracy and causes require own-input fullwindow/reference/substitution.',
        original_q_guard_changed=False,optimizer_steps=0,complete_cycles=0,GPU_calls=0,
        FP64_only_for_CPU_statistics=True,numerical_qualified=False,training_quality_qualified=False,final_q_causality_qualified=False)
    path=HERE/(PREFIX+'localization-readout-v1.json')
    with path.open('x')as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(output=ref(path),seconds=value['actual_CPU_seconds'],peak_RSS_bytes=peak)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(json.dumps(execute()if args.execute else dict(default_off=True,GPU_calls=0)))
