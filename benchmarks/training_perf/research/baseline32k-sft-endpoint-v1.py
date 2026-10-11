"""Independent CPU scan of saved adapter/Adam endpoints, without model imports."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import struct
import time


def scan(job):
    import numpy as np
    began = time.monotonic()
    result = json.loads((job/'worker/result.json').read_text())
    updates = result['measured_loop']['updates']
    parameter_count = {'e2b':100,'31b':220}[result['model']]
    tensor_count = 4*parameter_count
    ranks = []
    for rank in range(6):
        path = job/'worker'/f'rank{rank}.training-state.safetensors'
        with path.open('rb') as file:
            size = struct.unpack('<Q',file.read(8))[0]
            assert 0 < size < 2**20
            header_bytes = file.read(size)
            header = json.loads(header_bytes)
            with mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as mapped:
                payload = memoryview(mapped)[8+size:]
                digest = hashlib.sha256(payload).hexdigest()
                tensors = {name:entry for name,entry in header.items() if name != '__metadata__'}
                assert len(tensors) == tensor_count
                steps = 0
                spans = []
                for name,entry in tensors.items():
                    start,stop = entry['data_offsets']
                    spans.append((start,stop))
                    assert entry['dtype'] in ('F32','BF16')
                    dtype = '<f4' if entry['dtype']=='F32' else '<u2'
                    values = np.frombuffer(payload,dtype=dtype,count=(stop-start)//np.dtype(dtype).itemsize,offset=start)
                    assert values.size == int(np.prod(entry['shape'],dtype=np.int64))
                    for offset in range(0,values.size,2**20):
                        part = values[offset:offset+2**20]
                        assert np.isfinite(part).all() if entry['dtype']=='F32' else ((part & 0x7f80)!=0x7f80).all()
                        del part
                    if name.endswith('_step'):
                        assert entry['shape'] == [] and entry['dtype']=='F32' and float(values[0]) == updates
                        steps += 1
                    del values
                spans.sort()
                assert spans[0][0]==0 and spans[-1][1]==len(payload)
                assert all(a[1]==b[0] for a,b in zip(spans,spans[1:])) and steps == parameter_count
                del payload
        ranks.append(dict(rank=rank,path=str(path),payload_sha256=digest,header_sha256=hashlib.sha256(header_bytes).hexdigest(),tensors_finite=tensor_count,Adam_step_scalars=steps,actual_steps=updates))
    return dict(passed=True,per_rank=ranks,seconds=time.monotonic()-began,
        scope='One CPU payload pass per new saved endpoint; finite adapter/Adam values and actual update counts. No absolute gradient accuracy or quality claim.',
        numerical_qualified=False,pilot_qualified=False,broader_qualified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    report = scan(args.job.resolve())
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=report['passed'],ranks=len(report['per_rank']),updates=report['per_rank'][0]['actual_steps'],seconds=report['seconds'])))
