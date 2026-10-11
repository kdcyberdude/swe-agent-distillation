"""CPU-only sparse audit of a retained FP32 oracle; never changes an earned gate."""
import argparse
from decimal import Decimal, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

HERE = Path(__file__).resolve().parent
PREP = HERE/'baseline32k-large-attention-sparse-reference-PREP-v1.json'


def read(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 2**20:
        raise ValueError('Compact pinned metadata only')
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def stat(path):
    s = Path(path).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


class Sparse:
    def __init__(self, item, expected_stat, np):
        self.path = Path(item['path']); self.expected_stat = expected_stat; self.np = np
        self.bytes = 0
        if stat(self.path) != expected_stat or expected_stat[2] != item['bytes']:
            raise ValueError('Payload stat changed: stop rather than silently rehash or reuse')
        with self.path.open('rb') as handle:
            raw = handle.read(8); length = struct.unpack('<Q',raw)[0]
            if not 0 < length <= 2**16:
                raise ValueError('Bounded safetensors header')
            raw = handle.read(length)
        self.header = json.loads(raw); self.base = 8+length; self.bytes += self.base

    def values(self, name, first, count, shape, dtype):
        item = self.header[name]; size = 2 if dtype == 'BF16' else 4
        if item['shape'] != shape or item['dtype'] != dtype:
            raise ValueError('Represented tensor shape and dtype')
        lo, hi = item['data_offsets']
        if (hi-lo != math.prod(shape)*size or not 0 <= first < first+count <= math.prod(shape)
                or not 0 <= lo < hi <= self.expected_stat[2]-self.base):
            raise ValueError('Exact contiguous serialized logical tensor range')
        if self.bytes+count*size > 32*2**20:
            raise ValueError('Sparse read cap')
        with self.path.open('rb') as handle:
            handle.seek(self.base+lo+first*size); raw = handle.read(count*size)
        if len(raw) != count*size:
            raise ValueError('Complete sparse read')
        self.bytes += len(raw)
        if dtype == 'BF16':
            return (self.np.frombuffer(raw,dtype='<u2').astype('uint32')<<16).view('float32').astype('float64')
        return self.np.frombuffer(raw,dtype='<f4').astype('float64')

    def close(self):
        if stat(self.path) != self.expected_stat:
            raise ValueError('Payload changed during sparse read')


def gamma(n, u):
    return n*u/(1-n*u)


def bf16(np, value):
    f = np.asarray(value,dtype='float32')
    bits = f.view('uint32')
    rounded = bits + np.uint32(0x7fff) + ((bits>>16)&1)
    return (rounded&np.uint32(0xffff0000)).view('float32').astype('float64')


def probabilities(np, scores):
    # Decimal exp/division avoids an assumed libm-exp accuracy bound. The input
    # scores still have the declared FP64 dot-product uncertainty below.
    with localcontext() as context:
        context.prec = 50
        values = [Decimal.from_float(float(s)) for s in scores]
        maximum = max(values)
        exps = [(s-maximum).exp() for s in values]
        total = sum(exps,Decimal(0))
        return np.asarray([float(p/total) for p in exps],dtype='float64')


def run(destination):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.sched_getaffinity(0) != {44}:
        raise ValueError('Authorized isolated CPU44 only')
    plan, plan_sha = read(PREP)
    if plan['default_off'] is not True or plan['GPU_calls'] != 0:
        raise ValueError('Sparse CPU audit contract')
    report, report_sha = read(plan['integration_readout']['path'])
    packet, packet_sha = read(plan['integration_packet']['path'])
    if report_sha != plan['integration_readout']['sha256'] or packet_sha != plan['integration_packet']['sha256']:
        raise ValueError('Unchanged earned metadata')
    import numpy as np
    start = time.monotonic(); u = 2**-53; tiny = np.finfo('float64').tiny
    payload = Sparse(packet['fixture_records'][0]['tensors']['payload'],
        packet['fixture_stable_stat'][packet['fixture_records'][0]['tensors']['payload']['path']],np)
    reference = Sparse(packet['retained_FP32_reference'],
        packet['fixture_stable_stat'][packet['retained_FP32_reference']['path']],np)
    meta = packet['fixture_metadata']['tensors']
    if any(meta[n]['dtype'] != 'torch.bfloat16' for n in ('Q','K','V','gO')):
        raise ValueError('Same represented BF16 inputs')
    strides = dict(Q=[31522816,512,16384,1],K=[3940352,512,2048,1],
        V=[3940352,512,2048,1],gO=[31522816,16384,512,1])
    if any(meta[n]['stride'] != s for n,s in strides.items()):
        raise ValueError('Original captured input layout witness; serialized slices are logically contiguous')
    if (packet['fixture_metadata']['window'] is not None or packet['fixture_metadata']['scaling'] != 1 or
            packet['fixture_metadata']['mask_length'] != 1924):
        raise ValueError('Exact causal mask/query scale contract')
    cache = {}
    def operands(head, position):
        kv = head//8
        if kv not in cache:
            cache[kv] = tuple(payload.values(n,kv*1924*512,1924*512,[1,4,1924,512],'BF16').reshape(1924,512)
                for n in ('K','V'))
        k,v = (x[:position+1] for x in cache[kv])
        q = payload.values('Q',(head*1924+position)*512,512,[1,32,1924,512],'BF16')
        scores = k@q
        score_bound = gamma(512,u)*(np.abs(k)@np.abs(q))
        p = probabilities(np,scores)
        # Inflated roundoff envelope: FP64 dot model, Decimal50 rounding,
        # conversion to FP64, and score-to-softmax perturbation.
        relative_p = math.expm1(2*float(score_bound.max())) + 4*u + 1e-44
        p_bound = 4*(np.abs(p)*relative_p+tiny)
        if not all(np.isfinite(x).all() for x in (k,v,q,scores,p,p_bound)):
            raise ValueError('Finite same represented sparse operands')
        return k,v,q,p,p_bound
    ys = []
    for item in plan['Y_coordinates']:
        if time.monotonic()-start > 55: raise TimeoutError('Bounded sparse CPU arithmetic')
        position,head,column = item['position'],item['head'],item['column']
        k,v,q,p,p_bound = operands(head,position)
        products = p*v[:,column]
        ideal = float(products.sum())
        uncertainty = 4*(float(p_bound@np.abs(v[:,column]))+gamma(len(p),u)*float(np.abs(products).sum())+tiny)
        saved = float(reference.values('Y',(position*32+head)*512+column,1,[1,1924,32,512],'F32')[0])
        if saved != item['reference']: raise ValueError('Actual retained FP32 coordinate identity')
        high = bf16(np,p.astype('float32')); low = bf16(np,p.astype('float32').astype('float64')-high)
        split = high+low
        split_value = float(split@v[:,column])
        pack_error = float(np.abs((split-p)*v[:,column]).sum())
        ys.append(dict(**item,CPU64_ideal=ideal,CPU64_uncertainty_bound=uncertainty,
            retained_FP32_error=abs(saved-ideal),native_shared_error=abs(item['observed']-ideal),
            native_failure_persists_with_original_absolute_limit=abs(item['observed']-ideal)-uncertainty>item['limit'],
            retained_FP32_within_original_absolute_limit=abs(saved-ideal)+uncertainty<=item['limit'],
            ideal_probability_dual_split_value=split_value,ideal_probability_pack_absolute_bound=pack_error,
            ideal_probability_pack_then_BF16=float(bf16(np,split_value)),
            absolute_product_sum=float(np.abs(products).sum())))
    gs = []
    outliers = report['comparisons']['gQ']['native_to_FP32']['first32_outliers']
    for row in plan['gQ_rows']:
        if time.monotonic()-start > 55: raise TimeoutError('Bounded sparse CPU arithmetic')
        head,position = divmod(row,1924)
        k,v,q,p,p_bound = operands(head,position)
        incoming = payload.values('gO',(position*32+head)*512,512,[1,1924,32,512],'BF16')
        dp = v@incoming
        dp_bound = gamma(512,u)*(np.abs(v)@np.abs(incoming))
        delta = float(p@dp)
        delta_bound = float(np.abs(p)@dp_bound+p_bound@(np.abs(dp)+dp_bound))+gamma(len(p),u)*float(np.abs(p*dp).sum())
        ds = p*(dp-delta)
        ds_bound = 4*(np.abs(p)*(dp_bound+delta_bound)+p_bound*(np.abs(dp-delta)+dp_bound+delta_bound)
            +gamma(2,u)*np.abs(p)*(np.abs(dp)+abs(delta))+tiny)
        ideal = ds@k
        uncertainty = 4*(ds_bound@np.abs(k)+gamma(len(p),u)*(np.abs(ds)@np.abs(k))+tiny)
        saved = reference.values('gQ',row*512,512,[1,32,1924,512],'F32')
        selected = []
        for item in outliers:
            if item['flat_row'] != row: continue
            col = item['column']
            if float(saved[col]) != item['reference']: raise ValueError('Retained gQ coordinate identity')
            selected.append(dict(**item,CPU64_ideal=float(ideal[col]),CPU64_uncertainty_bound=float(uncertainty[col]),
                retained_FP32_error=abs(float(saved[col]-ideal[col])),native_shared_error=abs(item['observed']-float(ideal[col])),
                native_failure_persists_with_original_absolute_limit=abs(item['observed']-float(ideal[col]))-float(uncertainty[col])>item['limit'],
                retained_FP32_within_original_absolute_limit=abs(float(saved[col]-ideal[col]))+float(uncertainty[col])<=item['limit']))
        gs.append(dict(flat_row=row,head=head,position=position,selected_outliers=selected,
            retained_FP32_row_relative_L2=float(np.linalg.norm(saved-ideal)/max(np.linalg.norm(ideal),tiny)),
            retained_FP32_row_max_absolute_error=float(np.max(np.abs(saved-ideal))),
            CPU64_row_max_uncertainty_bound=float(uncertainty.max())))
    payload.close(); reference.close()
    result = dict(schema='baseline32k_large_attention_sparse_reference_audit_v1',
        PREP=dict(path=str(PREP),sha256=plan_sha),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        wall_seconds=time.monotonic()-start,sparse_input_bytes=payload.bytes,sparse_reference_bytes=reference.bytes,
        CPU_precision='FP64 arithmetic plus Decimal50 exp/normalization; no FP64GPU',
        uncertainty_contract=plan['uncertainty_contract'],Y_coordinates=ys,gQ_rows=gs,
        GPU_calls=0,framework_imports=0,full_payload_rehash=False,full_model_loaded=False,
        numerical_qualified=False,full_tensor_oracle_certified=False,training_quality_qualified=False,
        scope='Sparse diagnostic only. Original gates and rejected result remain unchanged; ideal-P packing simulation does not reproduce actual CUDA logits/softmax/reduction.')
    if not destination.is_absolute() or destination.parent != HERE: raise ValueError('New local compact result')
    raw = json.dumps(result,indent=2,allow_nan=False)+'\n'
    if len(raw.encode())>32*2**20: raise ValueError('Output cap')
    with destination.open('x') as handle: handle.write(raw)
    selected = [item for row in gs for item in row['selected_outliers']]
    print(json.dumps(dict(path=str(destination),wall_seconds=result['wall_seconds'],
        sparse_read_bytes=payload.bytes+reference.bytes,Y_failures_persist=sum(x['native_failure_persists_with_original_absolute_limit'] for x in ys),
        Y_saved_FP32_within_original_limit=sum(x['retained_FP32_within_original_absolute_limit'] for x in ys),
        selected_gQ_count=len(selected),gQ_failures_persist=sum(x['native_failure_persists_with_original_absolute_limit'] for x in selected),
        gQ_saved_FP32_within_original_limit=sum(x['retained_FP32_within_original_absolute_limit'] for x in selected))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.output is None: print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
    else: run(args.output)
