"""Default-off exact represented-input oracle for two retained local coordinates.

BF16 products and dot sums are integer dyadics. Directed 80-digit Decimal
intervals enclose softmax and its scalar VJP; no framework or GPU is used.
"""
import argparse
from array import array
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-small-default-20261011-'
DOWN = Context(prec=80, rounding=ROUND_FLOOR)
UP = Context(prec=80, rounding=ROUND_CEILING)
ZERO = (Decimal(0), Decimal(0))
CASES = (('gK', 24124, 121), ('gV', 922, 186))
POLICY = {'CPU_affinity': [43], 'RSS_cap_bytes': 512 * 2**20, 'worker_seconds': 120,
    'represented_slice_cap_bytes': 9 * 2**20, 'header_cap_bytes': 65536,
    'tokens': 32768, 'query_heads': 8, 'KV_heads': 1, 'dimension': 256,
    'sliding_window': 512, 'scaling': 1, 'Decimal_precision': 80,
    'oracle_width_limit': '0.001 * unchanged original coordinate budget',
    'candidate_reruns': 0, 'new_fixtures': 0, 'GPU_calls': 0, 'FP64_GPU_calls': 0}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def add(a, b):
    return DOWN.add(a[0], b[0]), UP.add(a[1], b[1])


def sub(a, b):
    return DOWN.subtract(a[0], b[1]), UP.subtract(a[1], b[0])


def mul(a, b):
    return (min(DOWN.multiply(x, y) for x in a for y in b),
            max(UP.multiply(x, y) for x in a for y in b))


def positive_divide(a, b):
    require(a[0] >= 0 and b[0] > 0, 'Positive softmax division')
    return DOWN.divide(a[0], b[1]), UP.divide(a[1], b[0])


def exponential(a):
    # Decimal.exp is correctly rounded HALF_EVEN. Adjacent decimal values
    # enclose its endpoint error; monotonicity encloses the real interval.
    return DOWN.next_minus(DOWN.exp(a[0])), UP.next_plus(UP.exp(a[1]))


def bf16(bits):
    exponent, fraction = (bits >> 7) & 255, bits & 127
    require(exponent != 255, 'Finite represented BF16 required')
    sign = -1 if bits & 32768 else 1
    return sign * (fraction if exponent == 0 else 128 + fraction), (-133 if exponent == 0 else exponent - 134)


def dyadic(mantissa, exponent):
    if exponent >= 0:
        value = Decimal(mantissa << exponent)
        return value, value
    a, b = Decimal(mantissa), Decimal(1 << -exponent)
    return DOWN.divide(a, b), UP.divide(a, b)


def exact_dot(left, right):
    terms = [(a*b, ea+eb) for (a, ea), (b, eb) in zip(left, right) if a and b]
    if not terms:
        return ZERO
    exponent = min(e for _, e in terms)
    return dyadic(sum(m << (e-exponent) for m, e in terms), exponent)


def scalar_contribution(kind, query, incoming, keys, values, target_key, feature):
    """One head/query contributes to shared gK or gV, with every local key.

    p_j=exp(q.k_j)/sum_i exp(q.k_i). gV_j=p_j*gY.
    gK_j=p_j*(gY.v_j-sum_i p_i*(gY.v_i))*q.
    This is the ideal derivative for identical represented BF16 inputs.
    """
    scores = {index: exact_dot(query, key) for index, key in keys.items()}
    anchor = max(value[1] for value in scores.values())
    weights = {index: exponential(sub(score, (anchor, anchor))) for index, score in scores.items()}
    denominator = ZERO
    for weight in weights.values():
        denominator = add(denominator, weight)
    probabilities = {index: positive_divide(weight, denominator) for index, weight in weights.items()}
    p = probabilities[target_key]
    if kind == 'gV':
        return mul(p, dyadic(*incoming[feature]))
    require(kind == 'gK' and set(keys) == set(values), 'Exact local gK value support')
    dp = {index: exact_dot(incoming, value) for index, value in values.items()}
    center = ZERO
    for index, probability in probabilities.items():
        center = add(center, mul(probability, dp[index]))
    return mul(mul(p, sub(dp[target_key], center)), dyadic(*query[feature]))


def identity(stat):
    return dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


class Inputs:
    def __init__(self, plan, result):
        self.plan, self.bytes, self.slices = plan, 0, []
        self.fd = os.open(plan['fixture']['path'], os.O_RDONLY | os.O_NOFOLLOW)
        require(identity(os.fstat(self.fd)) == plan['fixture']['closed_identity'], 'Closed fixture/openFD identity')
        prefix = os.pread(self.fd, 8, 0)
        require(len(prefix) == 8, 'Safetensors prefix')
        length = int.from_bytes(prefix, 'little')
        require(0 < length <= POLICY['header_cap_bytes'] - 8, '64KiB header bound')
        raw = os.pread(self.fd, length, 8)
        require(len(raw) == length, 'Complete header')
        self.header_bytes, self.offset = length + 8, length + 8
        self.header_sha256 = hashlib.sha256(prefix + raw).hexdigest()
        require(self.header_sha256 == plan['root_fixture_header_sha256'], 'Root-bound exact fixture header')
        self.header = json.loads(raw)
        require(set(self.header) == set(result['tensor_metadata']), 'Original writer tensor name closure')
        for name, metadata in result['tensor_metadata'].items():
            item = self.header[name]
            dtype = {'torch.bfloat16': 'BF16', 'torch.float32': 'F32'}[metadata['dtype']]
            require(item['dtype'] == dtype and item['shape'] == metadata['shape'], 'Original writer layout: ' + name)
            elements = 1
            for size in item['shape']:
                elements *= size
            width = {'BF16': 2, 'F32': 4}[dtype]
            require(item['data_offsets'][1] - item['data_offsets'][0] == width * elements
                and 0 <= item['data_offsets'][0] <= item['data_offsets'][1] <= os.fstat(self.fd).st_size - self.offset,
                'Closed original tensor extent: ' + name)

    def tensor(self, name, start, count):
        require(identity(os.fstat(self.fd)) == self.plan['fixture']['closed_identity'], 'Fixture changed before slice')
        item = self.header[name]
        require(item['dtype'] == 'BF16' and 0 <= 2*start <= 2*(start+count) <= item['data_offsets'][1]-item['data_offsets'][0],
            'Bounded BF16 slice')
        self.bytes += 2 * count
        require(self.bytes <= POLICY['represented_slice_cap_bytes'], '9MiB original represented slice bound')
        offset = self.offset + item['data_offsets'][0] + 2*start
        raw = os.pread(self.fd, 2*count, offset)
        require(len(raw) == 2*count and identity(os.fstat(self.fd)) == self.plan['fixture']['closed_identity'],
            'Closed complete slice')
        self.slices.append(dict(tensor=name, start=start, count=count, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        bits = array('H')
        bits.frombytes(raw)
        if sys.byteorder != 'little':
            bits.byteswap()
        return bits

    def block(self, name, start, stop):
        raw = self.tensor(name, start*256, (stop-start)*256)
        return {index: [bf16(value) for value in raw[(index-start)*256:(index-start+1)*256]] for index in range(start, stop)}

    def close(self):
        require(identity(os.fstat(self.fd)) == self.plan['fixture']['closed_identity'], 'Final closed openFD identity')
        os.close(self.fd)


def interval_distance(actual, truth):
    return max(Decimal(0), DOWN.subtract(truth[0], actual), DOWN.subtract(actual, truth[1])), max(
        UP.subtract(actual, truth[0]), UP.subtract(truth[1], actual))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"tensor_payload_reads":0}')
        return
    require(args.plan and args.output and not args.output.exists(), 'Root plan and fresh scalar output required')
    preparation_path = HERE / (PREFIX + 'local-scalar-oracle-PREP-v1.json')
    preparation, plan = json.loads(preparation_path.read_text()), json.loads(args.plan.read_text())
    require(set(plan) == set(preparation) and plan['dispatch_allowed'] is True
        and plan['root_authorized_once'] is True and plan['source_review_passed'] is True,
        'Explicit independent root scalar-oracle admission')
    mutable = {'dispatch_allowed', 'root_authorized_once', 'source_review_passed', 'root_fixture_header_sha256', 'root_provenance_review'}
    for key, value in preparation.items():
        if key not in mutable:
            require(plan[key] == value, 'Protected scalar oracle protocol: ' + key)
    for path, digest in plan['source_sha256'].items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, 'Frozen scalar source/metadata: ' + path)
    review = plan['root_provenance_review']
    raw = Path(review['path']).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == review['sha256'], 'Pinned root provenance review')
    reviewed = json.loads(raw)
    require(reviewed['passed'] is True and reviewed['closed_same_represented_input_provenance_verified'] is True
        and reviewed['original_worker_result_sha256'] == plan['original_worker_result_sha256']
        and reviewed['writer_fixture_sha256'] == plan['fixture']['writer_sha256']
        and reviewed['closed_identity'] == plan['fixture']['closed_identity']
        and reviewed['header_sha256'] == plan['root_fixture_header_sha256'], 'Root must close original writer/header/stat provenance')
    require(sorted(os.sched_getaffinity(0)) == POLICY['CPU_affinity'], 'Root-only CPU43 allocation')
    resource.setrlimit(resource.RLIMIT_AS, (POLICY['RSS_cap_bytes'], POLICY['RSS_cap_bytes']))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Scalar oracle120s bound')))
    signal.alarm(POLICY['worker_seconds'])
    started = time.monotonic()
    result = json.loads(Path(plan['original_worker_result_path']).read_text())
    reads = Inputs(plan, result)
    try:
        rows = result['incoming_support_rows']
        key_blocks = [reads.block('input.K', 512, 1025), reads.block('input.K', 24064, 24577)]
        value_block = reads.block('input.V', 24064, 24577)
        cases = []
        for kind, target, feature in CASES:
            truth = ZERO
            contributions = []
            participating = [row for row in rows if row-511 <= target <= row]
            require(participating == ([24575, 24576] if kind == 'gK' else [1023, 1024]), 'Exact sparse incoming support')
            source = key_blocks[1 if kind == 'gK' else 0]
            for row in participating:
                keys = {index: source[index] for index in range(row-511, row+1)}
                values = {index: value_block[index] for index in keys} if kind == 'gK' else {}
                for head in range(8):
                    query = [bf16(value) for value in reads.tensor('input.Q', (head*32768+row)*256, 256)]
                    incoming = [bf16(value) for value in reads.tensor('input.sparse_gY', (rows.index(row)*8+head)*256, 256)]
                    contribution = scalar_contribution(kind, query, incoming, keys, values, target, feature)
                    truth = add(truth, contribution)
                    contributions.append(dict(query_row=row, head=head, interval=list(map(str, contribution))))
            retained = plan['coordinates'][kind]
            budget = Decimal.from_float(retained['coordinate_budget'])
            width = UP.subtract(truth[1], truth[0])
            resolved = width <= DOWN.multiply(budget, Decimal('0.001'))
            arms = {}
            for arm in ('native', 'candidate'):
                actual = dyadic(*bf16(reads.tensor(arm + '.' + kind, target*256+feature, 1)[0]))
                require(actual[0] == actual[1], 'Exactly represented signal')
                if arm == 'candidate':
                    require(float(actual[0]) == retained['actual'], 'Original retained outlier matches metadata')
                low, high = interval_distance(actual[0], truth)
                arms[arm] = dict(represented_BF16=str(actual[0]), error_lower=str(low), error_upper=str(high),
                    certified_strict_failure=resolved and low > budget, certified_strict_pass=resolved and high <= budget)
            reference = {}
            for name in ('reference32', 'alternate32'):
                value = Decimal.from_float(retained['reference32' if name == 'reference32' else 'alternate32'])
                low, high = interval_distance(value, truth)
                reference[name] = dict(retained=str(value), error_lower=str(low), error_upper=str(high),
                    resolution_within_original_tenth_budget=high <= DOWN.multiply(budget, Decimal('.1')))
            cases.append(dict(signal=kind, index=[0, 0, target, feature], original_coordinate_budget=str(budget),
                original_strict_policy_unchanged=True, truth_interval=list(map(str, truth)), oracle_width=str(width),
                oracle_resolution_pass=resolved, head_query_contributions=contributions, arms=arms, original_oracles=reference))
        output = dict(schema='small_GRPO32K_two_local_scalar_exact_oracle_result_v1',
            status='TWO_LOCAL_SCALAR_COORDINATES_CERTIFIED' if all(c['oracle_resolution_pass'] for c in cases) else 'LOCAL_SCALAR_REFERENCE_RESOLUTION_HELD',
            policy=POLICY, cases=cases, plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
            source_sha256=plan['source_sha256'], fixture=plan['fixture'], header_sha256=reads.header_sha256,
            header_read_bytes=reads.header_bytes, represented_slice_bytes=reads.bytes, slice_receipts=reads.slices,
            elapsed_seconds=time.monotonic()-started, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            CPU_affinity=sorted(os.sched_getaffinity(0)), framework_imports=0, GPU_calls=0, FP64_GPU_calls=0,
            candidate_reruns=0, fullgradient_qualified=False, global_attention_qualified=False,
            fullmodel_or_trainingquality_qualified=False, fullcycle_qualified=False,
            classification_scope='Only two exact local shared-KV scalar coordinates with retained sparse incoming gradient.')
        with args.output.open('x') as stream:
            json.dump(output, stream, indent=2, allow_nan=False)
            stream.write('\n')
    finally:
        reads.close()
        signal.alarm(0)


if __name__ == '__main__':
    main()
