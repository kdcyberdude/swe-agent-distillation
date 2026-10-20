"""CPU-only exact exponent-layout costs on already captured host activations."""
import hashlib,json,resource,time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
torch.set_num_threads(1);began=time.monotonic();capture=A/'host_MLP_capture_readout_v1.json';proof=read(capture)
assert proof['passed'] and proof['all5_actual_GPU2_raw_host_MLP_records_retained']
rows=[]
for record in proof['host_MLP_inputs']:
    assert ref(record['path'])['sha256']==record['sha256']
    fields=load_file(record['path']);groups={'gate_up':torch.cat([fields['gate'].reshape(-1),fields['up'].reshape(-1)]),'down':fields['down'].reshape(-1)}
    for name,value in groups.items():
        bits=value.view(torch.int16).numpy().view(np.uint16);exponent=((bits>>7)&255).astype(np.uint8);n=bits.size;costs=[]
        for block in (16,32,64,128,256):
            assert n%block==0;blocks=exponent.reshape(-1,block);span=blocks.max(axis=1).astype(np.int16)-blocks.min(axis=1)
            for width in (2,3,4,5):
                escapes=int(np.count_nonzero(span>2**width-1));base_bytes=n*(8+width)//8
                # Keep the existing conservative int32 base/escape-index map.
                size=base_bytes+escapes*block*(8-width)//8+(n//block)*4
                costs.append(dict(block=block,exponent_bits=width,escaped_blocks=escapes,escape_fraction=escapes/(n//block),
                    bytes=size,ratio_to_raw=size/(n*2),existing_codec=block==128 and width==4))
        original=next(item for item in costs if item['existing_codec']);best=min(costs,key=lambda item:item['bytes'])
        rows.append(dict(layer=record['layer'],group=name,values=n,raw_bytes=n*2,original=original,best=best,costs=costs,
            zero_fraction=float(np.count_nonzero((bits&32767)==0)/n)))
    del fields,groups,value,bits,exponent,blocks,span
report=dict(schema='large_sft_host_MLP_exponent_layout_review_v1',source=ref(archive),capture=ref(capture),records=rows,
    original_encoded_bytes=sum(row['original']['bytes'] for row in rows),best_per_record_bytes=sum(row['best']['bytes'] for row in rows),
    raw_bytes=sum(row['raw_bytes'] for row in rows),seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
    scope='Exactbytecoston5actualfullrecordsand2groupsforfixed2/3/4/5exponentbits,16/32/64/128/256valueblocks,existingint32base/escapemap. Per-recordminimumisoptimisticselection,notasingleimplementedcodec. NoGPUcost,tail,trainingoverlap,speedup,orMFUclaim.',
    GPU_work=False,new_codec_implemented=False,MFU_qualified=False)
assert report['peak_RSS_bytes']<8*2**30
path=A/'host_MLP_exponent_layout_review_v1.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({key:value for key,value in report.items() if key not in ('records',)}))
print(json.dumps([dict(layer=row['layer'],group=row['group'],original_ratio=row['original']['ratio_to_raw'],best=row['best']) for row in rows]))
