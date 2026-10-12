"""CPU-only actual-mask and sparse BF16 primal correspondence; no model or CUDA imports."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
NATIVE=Path('/alex/gemma-swe-training-perf/native-early-capture-v4-queue/jobs/baseline32k-small-SFT-native-early-capture-v4/worker/native-early')
READOUT=HERE/'baseline32k-small-sft-native-early-capture-readout-v4.json'
OUTPUT=HERE/'baseline32k-small-sft-native-early-capture-correspondence-v4.json'

def require(condition,message):
    if not condition:raise ValueError(message)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def identity(path):
    stat=path.stat()
    return dict(device=stat.st_dev,inode=stat.st_ino,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)

def metadata(path):
    require(path.stat().st_size<=2**20,'Metadata exceeds1MiB: '+str(path))
    raw=path.read_bytes()
    return json.loads(raw),dict(path=str(path),bytes=len(raw),sha256=digest(raw))

class Stored:
    def __init__(self,record,*,small=False):
        self.path=Path(record['path']);self.initial=identity(self.path);self.ranges=[];self.payload_bytes=0
        require(self.initial['bytes']==record['bytes'],'Recorded payload size changed: '+str(self.path))
        self.full=None
        if small:
            require(record['bytes']<=2**20,'Small-file read cap')
            self.full=self.path.read_bytes()
            require(digest(self.full)==record['sha256'],'Actual small-file digest mismatch: '+str(self.path))
            prefix=self.full[:8]
        else:
            with self.path.open('rb') as file:prefix=file.read(8)
        require(len(prefix)==8,'Missing safetensors header length')
        length=struct.unpack('<Q',prefix)[0]
        require(0<length<=2**20 and 8+length<=self.initial['bytes'],'Unsupported safetensors header length')
        if self.full is not None:raw=self.full[8:8+length]
        else:
            with self.path.open('rb') as file:file.seek(8);raw=file.read(length)
        self.base=8+length;self.header=json.loads(raw);intervals=[]
        for name,item in self.header.items():
            if name=='__metadata__':continue
            require(set(item)=={'dtype','shape','data_offsets'},'Unsupported stored tensor fields: '+name)
            require(item['dtype'] in ('BF16','BOOL'),'Unsupported stored dtype: '+name)
            require(isinstance(item['shape'],list) and all(type(n) is int and n>0 for n in item['shape']),
                'Unsupported stored shape: '+name)
            offsets=item['data_offsets'];width=2 if item['dtype']=='BF16' else 1
            require(len(offsets)==2 and all(type(n) is int for n in offsets)
                and 0<=offsets[0]<offsets[1]<=self.initial['bytes']-self.base
                and offsets[1]-offsets[0]==math.prod(item['shape'])*width,
                'Unsupported tensor byte layout: '+name)
            intervals.append(offsets)
        intervals.sort()
        require(intervals and intervals[0][0]==0 and intervals[-1][1]==self.initial['bytes']-self.base
            and all(a[1]==b[0] for a,b in zip(intervals,intervals[1:])),
            'Unsupported overlapping/gapped/trailing tensor payload')
        self.provenance=dict(recorded=record,stat=self.initial,header_bytes=self.base,
            header_sha256=digest(prefix+raw),header=self.header,
            complete_payload_digest_independently_checked=small,
            layout='Safetensors contiguous C-order stored arrays; original CUDA strides are separate metadata.')

    def read(self,name,offset,count):
        item=self.header[name];start,end=item['data_offsets']
        require(0<=offset and 0<count and offset+count<=end-start,'Sparse read exceeds tensor')
        absolute=self.base+start+offset
        if self.full is not None:raw=self.full[absolute:absolute+count]
        else:
            with self.path.open('rb') as file:file.seek(absolute);raw=file.read(count)
        require(len(raw)==count,'Incomplete sparse read')
        self.payload_bytes+=count
        require(self.payload_bytes<=2**20,'Per-file sparse payload exceeds1MiB')
        self.ranges.append(dict(tensor=name,absolute_offset=absolute,bytes=count,sha256=digest(raw)))
        return raw

    def whole(self,name):
        a,b=self.header[name]['data_offsets']
        return self.read(name,0,b-a)

    def token_slice(self,name,start,rows):
        item=self.header[name];shape=item['shape']
        require(item['dtype']=='BF16' and len(shape)==4 and shape[0]==1,'Unsupported sparse BF16 batch layout')
        if name=='output':
            _,tokens,heads,dim=shape
            require(0<=start and start+rows<=tokens,'Output token slice bounds')
            return self.read(name,start*heads*dim*2,rows*heads*dim*2),[1,rows,heads,dim]
        require(name in ('query','key','value'),'Unsupported token axis: '+name)
        _,heads,tokens,dim=shape
        require(0<=start and start+rows<=tokens,'QKV token slice bounds')
        return b''.join(self.read(name,(head*tokens+start)*dim*2,rows*dim*2)
            for head in range(heads)),[1,heads,rows,dim]

    def finish(self):
        require(identity(self.path)==self.initial,'Payload stat changed during sparse analysis')
        return dict(self.provenance,actual_payload_bytes_read=self.payload_bytes,sparse_ranges=self.ranges)

def decode(raw):
    require(len(raw)%2==0,'BF16 byte alignment')
    words=struct.unpack('<'+str(len(raw)//2)+'H',raw)
    values=struct.unpack('<'+str(len(words))+'f',struct.pack('<'+str(len(words))+'I',*(x<<16 for x in words)))
    require(all(math.isfinite(x) for x in values),'Nonfinite sampled BF16 primal')
    return words,values

def compare(a,b):
    require(len(a)==len(b),'Primal sample sizes differ')
    aw,av=decode(a);bw,bv=decode(b)
    differences=[abs(x-y) for x,y in zip(av,bv)]
    square=math.fsum((x-y)**2 for x,y in zip(av,bv));native_square=math.fsum(x*x for x in av)
    ordered=sorted(differences)
    return dict(elements=len(av),finite=True,exact_word_mismatches=sum(x!=y for x,y in zip(aw,bw)),
        value_mismatches=sum(x!=y for x,y in zip(av,bv)),
        relative_L2_native_denominator=math.sqrt(square/native_square) if native_square else (0 if square==0 else None),
        maximum_absolute_delta=max(differences),native_RMS=math.sqrt(native_square/len(av)),
        absolute_delta_quantiles={key:ordered[min(len(ordered)-1,int((len(ordered)-1)*p))]
            for key,p in [('p50',.5),('p90',.9),('p99',.99)]},
        worst_flat_indices=sorted(range(len(av)),key=lambda i:differences[i],reverse=True)[:5],
        native_square_sum=native_square,delta_square_sum=square)

def run():
    began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s sparse CPU analysis bound')))
    signal.alarm(60)
    require(len(__import__('os').sched_getaffinity(0))==1,'Exactly one CPU affinity required')
    require(sys.byteorder=='little','Unsupported host byte order')
    native,native_record=metadata(NATIVE/'metadata.json');readout,readout_record=metadata(READOUT)
    require(readout['metadata_capture_complete'] and readout['native_all6_preclip_frontier_complete']
        and readout['native_all6_cleanup_complete'] and readout['zero_clip_Adam_reset_verified'],
        'Closed all-six native capture prerequisite')
    require(any(row['path']==native_record['path'] and row['sha256']==native_record['sha256']
        for row in readout['evidence']),'Native metadata does not match root closed receipt')
    anchor=native['layer33'];candidate=anchor['counterpart'];candidate_meta_path=Path(candidate['payload']['path']).with_name('metadata.json')
    candidate_meta,candidate_meta_record=metadata(candidate_meta_path)
    require(candidate_meta==candidate and native['inputs_sha256']==candidate['inputs_sha256']
        and native['inputs']==candidate['inputs'] and anchor['initial_adapter_sha256']==candidate['actual_initial_adapter_sha256']
        and anchor['layer']==candidate['layer']==33 and anchor['rank']==candidate['rank']==2
        and anchor['repetition']==candidate['source_repetition']==0,
        'Native/candidate source-ordered checkpoint/input/rank/repetition provenance mismatch')
    call=native['layer1'];tokens=call['q_length'];window=call['module_window']
    require(tokens==call['kv_length']==32212 and window==512 and call['actual_mask']['dtype']=='torch.bool'
        and call['actual_mask']['shape']==[1,1,tokens,tokens] and call['producer_object_matches_passed']
        and call['scale']==candidate['scale']==1.0 and call['dropout']==candidate['dropout']==0.0,
        'Unsupported actual mask/call geometry')
    masks=Stored(native['files']['mask-rows'],small=True);anchors=Stored(native['files']['anchors'],small=True)
    previous=Stored(candidate['payload'])
    rows=call['actual_mask_row_indices']
    require(set(masks.header)=={'query_'+str(q) for q in rows},'Mask archive names do not match actual rows')
    mask_rows=[]
    for q in rows:
        name='query_'+str(q);item=masks.header[name]
        require(item['dtype']=='BOOL' and item['shape']==[1,1,1,tokens],'Unsupported actual BOOL mask row')
        actual=masks.whole(name)
        require(all(x in (0,1) for x in actual),'Noncanonical BOOL mask bytes')
        expected=bytes(int(k<=q and k>q-window) for k in range(tokens))
        bad=[k for k,(a,b) in enumerate(zip(actual,expected)) if a!=b]
        mask_rows.append(dict(query=q,allowed_keys=sum(actual),expected_allowed_keys=sum(expected),
            mismatches=len(bad),first_mismatch_keys=bad[:16],actual_sha256=digest(actual),predicate_sha256=digest(expected)))
    starts=anchor['token_row_starts'];count=anchor['rows_per_slice'];comparisons=[];by_tensor={}
    require(count==8 and starts==[0,16102,32204],'Unsupported native sampled anchor positions')
    require(set(anchors.header)=={name+'_'+str(start) for name in ('query','key','value','output') for start in starts},
        'Anchor archive names do not match retained source positions')
    for name in ('query','key','value','output'):
        require(previous.header[name]['shape']==candidate['shapes'][name]==anchor['tensors'][name]['shape']
            and previous.header[name]['dtype']=='BF16','Candidate/native whole tensor geometry mismatch: '+name)
        native_all=[];candidate_all=[]
        for start in starts:
            key=name+'_'+str(start);a=anchors.whole(key);b,shape=previous.token_slice(name,start,count)
            require(anchors.header[key]['dtype']=='BF16' and anchors.header[key]['shape']==shape,
                'Native/candidate sampled array layout mismatch: '+key)
            comparison=compare(a,b);native_all.append(a);candidate_all.append(b)
            comparisons.append(dict(tensor=name,token_start=start,token_rows=count,stored_shape=shape,
                native_sample_sha256=digest(a),candidate_sample_sha256=digest(b),**comparison))
        by_tensor[name]=compare(b''.join(native_all),b''.join(candidate_all))
    masking=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py'
    masking_raw=masking.read_bytes()
    require(digest(masking_raw)==native['source_sha256'][str(masking)],'Actual mask-construction source changed')
    result=dict(schema='native_early_capture_sparse_correspondence_v4',created_UTC=datetime.now(timezone.utc).isoformat(),
        completed=True,source=dict(path=str(Path(__file__).resolve()),sha256=digest(Path(__file__).read_bytes())),
        evidence=[native_record,readout_record,candidate_meta_record],
        source_contract=dict(masking_source_sha256=digest(masking_raw),
            predicate='allowed(q,k) = (k <= q) and (k > q - 512)',
            inputs=native['inputs'],reported_inputs_sha256=native['inputs_sha256'],input_payload_rehashed=False,
            initial_adapter_sha256=anchor['initial_adapter_sha256'],native_source_sha256=native['source_sha256']),
        mask=dict(archived_rows=mask_rows,all_archived_rows_pass=all(row['mismatches']==0 for row in mask_rows),
            archived_elements=len(rows)*tokens,full_unarchived_mask_equivalence='UNKNOWN',
            scope='Every retained native row checked over all32212 keys. Other rows are not read; native source/call construction is separately pinned.'),
        layer33=dict(comparisons=comparisons,aggregate_by_tensor=by_tensor,
            sampled_primal_difference=any(item['value_mismatches'] for item in comparisons),
            scope='Three8-token native/candidate primal slices per Q/K/V/Y, same checkpoint/document/rank/repetition; sampled forward correspondence only.'),
        payload_provenance=dict(mask=masks.finish(),native_anchors=anchors.finish(),candidate=previous.finish(),
            native_layer1_operands_payload_bytes_read=0),
        qualification=dict(exact_word_comparisons='Diagnostics only',absolute_numerical=False,
            prior_whole_pilot_raw_gradient_and_state_gates='Remain failed; no tolerance changed',
            first_local_divergence='UNKNOWN',gradient_correctness='UNKNOWN',training_quality=False,
            sustained_performance=False,useful_MFU=None),
        resources=dict(CPU_affinity_count=1,framework_GPU_or_queue_calls=0,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            elapsed_seconds=time.monotonic()-began,actualanalysis_seconds_limit=60,output_bytes_limit=2*2**20))
    require(result['resources']['peak_RSS_bytes']<=2**30,'1GiB RSS budget exceeded')
    require(not any(name in sys.modules for name in ('torch','transformers','safetensors','triton','numpy')),
        'Unexpected framework import')
    signal.alarm(0)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=run();raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    require(len(raw.encode())<=2*2**20,'2MiB output cap exceeded')
    if args.check:print(raw)
    else:
        with OUTPUT.open('x') as file:file.write(raw)
