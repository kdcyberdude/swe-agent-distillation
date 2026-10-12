"""Closed BF16 past-window K/V localization; no model, GPU or policy change."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
HERE=Path(__file__).resolve().parent;PREFIX='baseline32k-large-grpo-depth-window-'
def require(value,message):
    if not value:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    with Path(path).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(Path(path).resolve()),sha256=digest)
def execute():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no GPU visibility')
    signal.alarm(60);start=time.monotonic()
    pair_path=HERE/(PREFIX+'paired-readout-v2.json');pair=read(pair_path)
    require(pair['native_all60_current_fields_reproduced'] and pair['learner_all60_current_fields_reproduced']
        and pair['native_all_original_controls_reproduced'] and pair['learner_all_original_controls_reproduced'],
        'Actual paired original controls precede past-position localization')
    fixture_path=HERE/(PREFIX+'native-input-v1.json');fixture=read(fixture_path)
    tokens=fixture['prompt_token_ids'];require(len(tokens)==1610,'Original represented native prefix only')
    native=read(pair['native_depth']['path']);learner=read(pair['learner_depth']['path'])
    import numpy as np
    layers={}
    for index in (21,25):
        native_row=native['rows'][index];learner_row=learner['rows'][index]
        arrays={}
        for side,row in (('native',native_row),('learner',learner_row)):
            item=row['fields']['KV_attended'];require(item['shape']==[16,1024,512]
                and ref(item['path'])['sha256']==item['sha256'],'Actual same BF16 field identity')
            bits=np.frombuffer(Path(item['path']).read_bytes(),dtype='<u2')
            arrays[side]=(bits.astype('<u4')<<16).view('<f4').reshape(16,1024,512)
        require(all(np.isfinite(value).all() for value in arrays.values()),'Finite retained past K/V')
        layout=native_row['attended_layout'];blocks=layout['actual_blocks']
        require(layout['logical_pages']==list(range(36,101)) and len(blocks)==65
            and len(set(blocks))==65 and layout['logical_positions']==[586,1610],
            'Actual65 unique native physicalpages cover same1024 logicalpositions')
        parts={}
        for name,section in (('K',slice(0,256)),('V',slice(256,512))):
            a=arrays['native'][:,:,section];b=arrays['learner'][:,:,section]
            error=a-b;by_position=np.sqrt(np.sum(error.astype('float64')**2,axis=(0,2)))
            native_norm=np.sqrt(np.sum(a.astype('float64')**2,axis=(0,2)))
            maximum=np.max(np.abs(error),axis=(0,2));regions={}
            for region,begin,end in (('actual_reused_prefix',586,1216),('actual_fresh_target_chunk',1216,1610)):
                first,last=begin-586,end-586;num=float(np.sum(error[:,first:last,:].astype('float64')**2))
                den=float(np.sum(a[:,first:last,:].astype('float64')**2))
                regions[region]=dict(positions=[begin,end],relative_L2_against_native=(num/den)**.5,
                    squared_error=num,maximum_absolute_error=float(np.max(np.abs(error[:,first:last,:]))))
            largest=[]
            for offset in np.argsort(by_position)[-8:][::-1]:
                absolute=586+int(offset);plane=np.abs(error[:,offset,:]);head,dimension=np.unravel_index(np.argmax(plane),plane.shape)
                largest.append(dict(position=absolute,token_id=tokens[absolute],
                    actual_cache_region='reused_prefix' if absolute<1216 else 'fresh_target_chunk',
                    relative_L2_against_native=float(by_position[offset]/native_norm[offset]),
                    absolute_L2=float(by_position[offset]),max_abs=float(maximum[offset]),
                    max_error_KV_head=int(head),max_error_dimension=int(dimension),
                    native=float(a[head,offset,dimension]),learner=float(b[head,offset,dimension]),
                    logical_page=absolute//16,physical_block=blocks[absolute//16-36],physical_token_offset=absolute%16))
            parts[name]=dict(regions=regions,largest_position_L2_differences=largest,
                all1024_position_relative_L2_against_native=(by_position/native_norm).tolist())
        layers[str(index)]=dict(parts=parts,original_native_cache_shape=layout['physical_cache_shape'],
            original_native_cache_stride=layout['physical_cache_stride'],original_cache_storage_offset=layout['physical_cache_storage_offset'],
            repeated_current_row_correspondence_is_not_full_past_token_identity_proof=True)
    peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    require(peak<=512*2**20 and 'torch' not in sys.modules,'CPU≤512MiB/no framework or GPU')
    result=dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_CPU_seconds=time.monotonic()-start,
        current_process_peak_RSS_bytes=peak,source=ref(__file__),paired_evidence=ref(pair_path),
        original_prefix_fixture=ref(fixture_path),actual_prefix_cache_cut=1216,layers=layers,
        scope='Same represented token/absolute-position and declared native cache mapping; no actual earlier-layer or native warm-state capture exists at these past rows yet.',
        FP64_only_for_CPU_statistics=True,GPU_calls=0,optimizer_steps=0,new_rollouts=0,
        mathematical_equivalence_or_q_causality_qualified=False)
    path=HERE/(PREFIX+'past-position-localization-readout-v1.json')
    with path.open('x')as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(output=ref(path),seconds=result['actual_CPU_seconds'],peak_RSS_bytes=peak)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(json.dumps(execute()if args.execute else dict(default_off=True,GPU_calls=0)))
