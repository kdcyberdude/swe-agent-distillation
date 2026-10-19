"""Read only small captured tensor fields with stdlib while heavy audit is queued."""
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_qat_mtp_sampling_readout import frame_points

HERE = Path(__file__).parent
DTYPES = {'I64':('q',8), 'I32':('i',4), 'F32':('f',4), 'F64':('d',8)}
results = {}
read_bytes = 0
for label, version in (('A',461),('B',462)):
    spec = json.loads((HERE / f'{label}_spec_v{version}.json').read_text())
    work = Path(spec['work']) / 'results'
    native = json.loads((work / 'results.json').read_text())
    observed = {r['request_id']:r for r in native['phases'][2]['responses']}
    prompt = json.loads((work / 'input.json').read_text())['prompt_token_ids']
    capture = json.loads((work / 'native_sampling.json').read_text())
    records = []
    for record in capture['records']:
        requests = {}
        for internal in record['req_ids']:
            external, separator, suffix = internal.rpartition('-')
            assert separator and len(suffix)==8 and all(c in '0123456789abcdef' for c in suffix)
            requests[internal] = observed[external]
        path = work / record['file']
        with path.open('rb') as stream:
            raw = stream.read(8)
            length = struct.unpack('<Q', raw)[0]
            assert length < 2**20
            header = json.loads(stream.read(length))
            read_bytes += 8 + length
            small = {}
            for name, meta in header.items():
                if name in ('__metadata__','target_logits','draft_logits'): continue
                code, size = DTYPES[meta['dtype']]
                start, end = meta['data_offsets']
                assert end - start <= 2**20 and (end-start)%size==0
                stream.seek(8+length+start)
                raw = stream.read(end-start)
                read_bytes += len(raw)
                values = list(struct.unpack('<'+code*((end-start)//size),raw))
                shape = meta['shape']
                assert len(shape) in (1,2)
                if len(shape)==2:
                    values = [values[i*shape[1]:(i+1)*shape[1]] for i in range(shape[0])]
                small[name] = values
        readout = frame_points(record, small, requests, prompt, header['target_logits']['shape'][1])
        records.append(readout)
    results[label] = dict(records=records,
        all_active_GPU_params_expected=all(r['all_active_params_expected'] for r in records),
        all_active_CPU_GPU_equal=all(r['all_active_CPU_GPU_params_equal'] for r in records),
        all_sampled_prefixes_match=all(r['all_sampled_prefixes_match'] for r in records))
report = dict(preliminary=True, read_bytes=read_bytes, engines=results, Torch_imported='torch' in sys.modules,
    scope='Small header/index/state/ID reads only using stdlib. No logits, whole-file hashing, '
          'Torch, GPU execution or heavy profiling. Full official-reader integrity and numerical '
          'audit remain queued; this does not qualify model quality, timing or MFU.')
(HERE / 'preliminary_GPU_state_v464.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(read_bytes=read_bytes,Torch_imported=report['Torch_imported'],engines={k:{
    n:v[n] for n in ('all_active_GPU_params_expected','all_active_CPU_GPU_equal','all_sampled_prefixes_match')}
    for k,v in results.items()})))
