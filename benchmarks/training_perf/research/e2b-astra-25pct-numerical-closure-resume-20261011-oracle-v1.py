"""Four retained global-head0 gQ coordinates: exact BF16 dots, bounded CPU oracle.

No GPU, FP64 GPU operation, full matrix reference, training or policy relaxation.
"""
import argparse
from array import array
import ast
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-25pct-numerical-closure-resume-20261011'
DOWN = Context(prec=80, rounding=ROUND_FLOOR)
UP = Context(prec=80, rounding=ROUND_CEILING)
ZERO = (Decimal(0), Decimal(0))
N, D = 7437, 512


def require(value, message):
    if not value:
        raise ValueError(message)


def add(a, b):
    return DOWN.add(a[0], b[0]), UP.add(a[1], b[1])


def sub(a, b):
    return DOWN.subtract(a[0], b[1]), UP.subtract(a[1], b[0])


def mul(a, b):
    return (min(DOWN.multiply(x,y) for x in a for y in b),
            max(UP.multiply(x,y) for x in a for y in b))


def div_positive(a, b):
    require(a[0] >= 0 and b[0] > 0, 'Positive probability division')
    return DOWN.divide(a[0], b[1]), UP.divide(a[1], b[0])


def exponential(a):
    # Decimal.exp is correctly rounded HALF_EVEN; adjacent representable
    # decimal values enclose the real exponential at each interval endpoint.
    return DOWN.next_minus(DOWN.exp(a[0])), UP.next_plus(UP.exp(a[1]))


def bf16(bits):
    exponent, fraction = (bits >> 7) & 255, bits & 127
    require(exponent != 255, 'Finite represented BF16 operand')
    sign = -1 if bits & 32768 else 1
    return sign * (fraction if exponent == 0 else 128 + fraction), (-133 if exponent == 0 else exponent - 134)


def dyadic(mantissa, exponent):
    if exponent >= 0:
        value = Decimal(mantissa << exponent)
        return value, value
    numerator, denominator = Decimal(mantissa), Decimal(1 << -exponent)
    return DOWN.divide(numerator, denominator), UP.divide(numerator, denominator)


def exact_dot(left, right):
    terms = [(a*b, ea+eb) for (a,ea),(b,eb) in zip(left,right) if a and b]
    if not terms:
        return ZERO
    exponent = min(e for _,e in terms)
    integer = sum(m << (e-exponent) for m,e in terms)
    return dyadic(integer, exponent)


def oracle(query, incoming, keys, values, feature, rounded_scores=None):
    """One causal query prefix; only the requested gQ component is contracted."""
    query, incoming = list(map(bf16,query)), list(map(bf16,incoming))
    scores, dp, feature_values = [], [], []
    score64_comparison = []
    for index,(key,value) in enumerate(zip(keys,values)):
        key, value = list(map(bf16,key)), list(map(bf16,value))
        score = exact_dot(query,key)
        if rounded_scores is not None:
            represented = struct.unpack('<f',struct.pack('<f',rounded_scores[index]))[0]
            exact = Decimal.from_float(represented)
            score64_comparison.append(score)
            score = exact, exact
        scores.append(score)
        dp.append(exact_dot(incoming,value))
        feature_values.append(dyadic(*key[feature]))
    anchor = max(s[1] for s in scores)
    weights = [exponential(sub(s,(anchor,anchor))) for s in scores]
    denominator = ZERO
    for weight in weights:
        denominator = add(denominator,weight)
    probabilities = [div_positive(w,denominator) for w in weights]
    center = ZERO
    for probability,gradient in zip(probabilities,dp):
        center = add(center,mul(probability,gradient))
    answer, absolute_terms = ZERO, ZERO
    for probability,gradient,key in zip(probabilities,dp,feature_values):
        term = mul(mul(probability,sub(gradient,center)),key)
        answer = add(answer,term)
        absolute_terms = add(absolute_terms,(Decimal(0) if term[0] <= 0 <= term[1] else min(term[0].copy_abs(),term[1].copy_abs()),max(term[0].copy_abs(),term[1].copy_abs())))
    return answer, absolute_terms


class Inputs:
    def __init__(self, plan):
        self.plan, self.bytes = plan, 0

    def read(self, file, offset, count):
        self.bytes += count
        require(self.bytes <= 32 * 2**20, '32MiB represented-slice read budget')
        link = self.plan['inputs'][file]
        path = Path(link['path'])
        stat = path.stat()
        before = dict(device=stat.st_dev,inode=stat.st_ino,size=stat.st_size,mtime_ns=stat.st_mtime_ns)
        require(before == self.plan['closed_file_identities'][file], 'Root-bound closed represented input identity')
        with path.open('rb') as stream:
            stream.seek(offset)
            raw = stream.read(count)
        after = path.stat()
        require(len(raw) == count and before == dict(device=after.st_dev,inode=after.st_ino,size=after.st_size,mtime_ns=after.st_mtime_ns), 'Represented slice changed/truncated')
        return raw

    def tensor(self, file, name, shape, start=0, count=None):
        length = int.from_bytes(self.read(file,0,8),'little')
        require(0 < length <= 2**20, 'Bounded safetensors header')
        header = json.loads(self.read(file,8,length))[name]
        require(header['dtype'] == 'BF16' and header['shape'] == shape, 'Exact original BF16 represented layout')
        elements = 1
        for size in shape:
            elements *= size
        require(header['data_offsets'][1]-header['data_offsets'][0] == 2*elements, 'Exact represented tensor length')
        count = elements-start if count is None else count
        require(0 <= start <= start+count <= elements, 'Slice within tensor')
        raw = self.read(file,8+length+header['data_offsets'][0]+2*start,2*count)
        values = array('H')
        values.frombytes(raw)
        if sys.byteorder != 'little':
            values.byteswap()
        return values

    def npy(self, file, dtype, shape, start, count):
        prefix = self.read(file,0,8)
        require(prefix[:6] == b'\x93NUMPY' and prefix[6] in (1,2), 'Original NPY version')
        width = 2 if prefix[6] == 1 else 4
        length = int.from_bytes(self.read(file,8,width),'little')
        require(length < 65536, 'Compact NPY header')
        header = ast.literal_eval(self.read(file,8+width,length).decode().strip())
        require(header == dict(descr=dtype,fortran_order=False,shape=tuple(shape)), 'Original NPY dtype/shape/order')
        size = {'<f8':8,'<f4':4,'<u2':2}[dtype]
        raw = self.read(file,8+width+length+start*size,count*size)
        return struct.unpack('<'+{'<f8':'d','<f4':'f','<u2':'H'}[dtype]*count,raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"tensor_payload_reads":0}')
        return
    require(args.plan.resolve() == HERE/(PREFIX+'-admitted-v1.json'), 'Exact root CPU admission required')
    prepared = json.loads((HERE/(PREFIX+'-PREP-v1.json')).read_text())
    plan = json.loads(args.plan.read_text())
    require(plan['default_off'] is False and plan['dispatch_allowed'] is True and set(plan)==set(prepared), 'Explicit root CPU admission')
    for key,value in prepared.items():
        if key not in ('default_off','dispatch_allowed','closed_file_identities','root_source_review'):
            require(plan[key] == value, 'Protected oracle protocol: '+key)
    for path,digest in plan['source_sha256'].items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'Frozen oracle source/metadata')
    review_raw = Path(plan['root_source_review']['path']).read_bytes()
    require(hashlib.sha256(review_raw).hexdigest()==plan['root_source_review']['sha256']
            and json.loads(review_raw)['closed_same_represented_input_provenance_verified'] is True,
            'Root must close inherited fixture provenance; no unverified full-file hash reuse')
    require(not args.output.exists() and len(os.sched_getaffinity(0))==1,'One CPU and fresh result')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Oracle120s CPU bound')))
    signal.alarm(120)
    started = time.monotonic()
    reads = Inputs(plan)
    keys = reads.tensor('fixture','shared_key',[N,D])
    values = reads.tensor('AV','B',[N,D])
    cases = []
    for outlier in plan['coordinates']:
        row,feature = outlier['flat_row'],outlier['feature']
        q = reads.tensor('fixture','query',[1,8,N,D],row*D,D)
        incoming = reads.tensor('incoming','gY',[8,N,D],row*D,D)
        key_rows = [keys[i*D:(i+1)*D] for i in range(row+1)]
        value_rows = [values[i*D:(i+1)*D] for i in range(row+1)]
        truth,absolute_terms = oracle(q,incoming,key_rows,value_rows,feature)
        raw_scores = reads.npy('QK','<f8',[N,N],row*N,row+1)
        score32_oracle,_ = oracle(q,incoming,key_rows,value_rows,feature,raw_scores)
        actual32 = reads.npy('FP32gQ','<f4',[N,D],row*D+feature,1)[0]
        native_bits = reads.npy('nativegQ','<u2',[8,N,D],row*D+feature,1)[0]
        native = dyadic(*bf16(native_bits))[0]
        old = Decimal.from_float(outlier['reference64'])
        actual = Decimal.from_float(outlier['actual'])
        budget = Decimal.from_float(outlier['coordinate_budget'])
        radius = UP.subtract(truth[1],truth[0])
        require(radius <= DOWN.multiply(budget,Decimal('0.001')), 'Oracle resolution insufficient; no decision')
        distance_low = max(Decimal(0),DOWN.subtract(truth[0],actual),DOWN.subtract(actual,truth[1]))
        old_error_upper = max(UP.subtract(old,truth[0]),UP.subtract(truth[1],old))
        cases.append(dict(row=row,feature=feature,truth_interval=list(map(str,truth)),oracle_width=str(radius),
                          exact_score_then_high_precision_vjp=True,score32_then_high_precision_vjp_interval=list(map(str,score32_oracle)),
                          sum_absolute_gQ_terms_interval=list(map(str,absolute_terms)),retained_FP32_gQ=actual32,
                          retained_BF16_native_gQ=str(native),retained_BF16_diagnostic_gQ=str(actual),
                          original_coordinate_budget=str(budget),original_FP64_oracle_error_upper=str(old_error_upper),
                          diagnostic_error_lower=str(distance_low),strict_failure_robust_to_oracle_error=distance_low>budget,
                          original_strict_policy_unchanged=True,classification_scope='Only this coordinate; no candidate/native numerical promotion'))
    result = dict(status='FOUR_RETAINED_GLOBAL_GQ_ORACLE_DIAGNOSTIC_COMPLETE',cases=cases,represented_slice_bytes=reads.bytes,
                  seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  GPU_calls=0,new_FP64_GPU_GEMMs=0,new_training_updates=0,policy_relaxed=False,
                  compact_local_dQ_hold_closed=False,full_attention_qualified=False,goal_complete=False)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
