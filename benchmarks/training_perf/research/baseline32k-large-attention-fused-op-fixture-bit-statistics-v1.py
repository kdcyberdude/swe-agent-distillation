"""One CPU-only signed-zero/finite pass over actually closed BF16 fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'


def read(path):
    if path.stat().st_size>2**20:raise ValueError('Compact actual fixture metadata')
    return json.loads(path.read_text())


def run(destination):
    import numpy as np
    began=time.monotonic()
    plan=read(HERE/(PREFIX+'numerical-PREP-v1.json'))
    provenance=read(Path(plan['native_capture_readout']['path']))
    if not provenance['fixture_provenance_qualified']:raise ValueError('Actual native closed provenance required')
    result=dict(schema='baseline32k_native_BF16_fixture_CPU_bit_statistics_v1',cases=[],
        native_provenance=plan['native_capture_readout'],fixture_manifest=plan['fixture_manifest'],
        GPU_calls=0,Torch_imports=0,model_payload_reads=0,numerical_qualified=False,
        CPU_norm_accumulation_dtype='FP64 diagnostic statistics only; no GPU FP64 operations')
    total=0
    for row in plan['fixture_records']:
        case=dict(label=row['label'],query_start=row['query_start'],query_end=row['query_end'],operands={})
        for name,item in row['tensors'].items():
            path=Path(item['path']);s=path.stat();before=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
            if before!=plan['fixture_stable_stat'][str(path)]:raise ValueError('Unchanged retained file')
            digest=hashlib.sha256();count=zeros=negative_zero=nonfinite=0;sum_square=0.0;maximum=0.0
            with path.open('rb') as handle:
                for data in iter(lambda:handle.read(2**20),b''):
                    digest.update(data);total+=len(data)
                    bits=np.frombuffer(data,dtype='<u2');magnitude=bits&0x7fff
                    count+=bits.size;zeros+=int(np.count_nonzero(magnitude==0))
                    negative_zero+=int(np.count_nonzero(bits==0x8000))
                    nonfinite+=int(np.count_nonzero((magnitude&0x7f80)==0x7f80))
                    values=(bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
                    sum_square+=float(np.dot(values,values));maximum=max(maximum,float(np.max(np.abs(values))))
            s=path.stat();after=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
            if before!=after or digest.hexdigest()!=item['sha256'] or count*2!=item['bytes']:
                raise ValueError('Same-pass exact represented input identity')
            case['operands'][name]=dict(elements=count,signed_zero_count=zeros,negative_zero_count=negative_zero,
                nonzero_magnitude_count=count-zeros,nonfinite_count=nonfinite,norm_FP64_CPU=sum_square**.5,
                maximum_absolute_BF16_value=maximum,shape=item['shape'],sha256=item['sha256'])
        case['incoming_nonzero']=case['operands']['incoming']['nonzero_magnitude_count']>0
        case['dS_nonzero']=any(case['operands'][n]['nonzero_magnitude_count']>0 for n in ('ds_high','ds_low'))
        result['cases'].append(case)
    result.update(actual_payload_bytes_streamed=total,seconds=time.monotonic()-began,
        any_meaningful_incoming_and_dS=any(c['incoming_nonzero'] and c['dS_nonzero'] for c in result['cases']))
    if not destination.is_absolute() or destination.parent!=HERE:raise ValueError('New local compact output')
    with destination.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(dict(seconds=result['seconds'],bytes=total,cases=[dict(label=c['label'],
        incoming_nonzero=c['incoming_nonzero'],dS_nonzero=c['dS_nonzero']) for c in result['cases']])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
    else:run(args.output)
