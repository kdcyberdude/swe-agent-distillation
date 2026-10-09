"""CPU-only common-input RMSNorm reference; reads only six retained tensors."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PREREGISTRATION = HERE/'e2b-first-norm-fp64-v1-preregistration.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def decoded(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


GRID = decoded(np.arange(0x7f80, dtype=np.uint16))


def bracketing(values):
    magnitude = np.abs(values)
    assert np.isfinite(values).all() and (magnitude <= GRID[-1]).all()
    upper = np.searchsorted(GRID, magnitude)
    lower = np.maximum(upper-1, 0)
    return lower, upper


def rounded(values):
    lower, upper = bracketing(values)
    left, right = np.abs(values)-GRID[lower], GRID[upper]-np.abs(values)
    bits = np.where((left < right) | ((left == right) & (lower % 2 == 0)), lower, upper).astype(np.uint16)
    return bits | (np.signbit(values).astype(np.uint16) << 15)


def tensor(path, key):
    with Path(path).open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        header = json.loads(stream.read(size))
        item = header[key]
        assert item['dtype'] == 'BF16'
        begin, end = item['data_offsets']
        stream.seek(8+size+begin)
        raw = stream.read(end-begin)
    assert len(raw) == end-begin == math.prod(item['shape'])*2
    bits = np.frombuffer(raw, dtype='<u2').reshape(item['shape'])
    return bits, hashlib.sha256(raw).hexdigest()


def measures(bits, ideal, rne, budget):
    value = decoded(bits)
    error = value-ideal
    return {'elements': value.size, 'ideal_RNE_unequal_elements': int(np.count_nonzero(bits != rne)),
        'max_abs_error': float(np.max(np.abs(error))), 'RMSE': float(np.sqrt(np.mean(error**2))),
        'relative_L2_error': float(np.linalg.norm(error)/np.linalg.norm(ideal)),
        'diagnostic_budget_violations': int(np.count_nonzero(np.abs(error) > budget)),
        'max_error_to_budget_ratio': float(np.max(np.abs(error)/budget))}


def self_checks():
    assert rounded(np.array([1.00390625, 1.01171875])).tolist() == [0x3f80, 0x3f82]
    assert rounded(np.array([-0., 0., -1.00390625])).tolist() == [0x8000, 0, 0xbf80]
    # This value lies just above a BF16 midpoint but rounds to that midpoint in
    # FP32: direct conversion must retain the distinction before BF16 rounding.
    assert rounded(np.array([1.00390625+2**-30])).item() == 0x3f81
    assert rounded(np.array([2**-134])).item() == 0
    assert rounded(np.array([3*2**-134])).item() == 2
    return ['nearest-even midpoint', 'signed zero', 'FP64/FP32 double-rounding counterexample', 'subnormal ties']


def run(output):
    began = time.monotonic()
    protocol = json.loads(PREREGISTRATION.read_text())
    assert set(os.sched_getaffinity(0)) <= {32, 33}
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    for path, digest in protocol['source_sha256'].items():
        assert sha(path) == digest
    checks = self_checks()
    job = Path(protocol['job'])
    manifest = json.loads((job/'job.json').read_text())
    config = json.loads((job/'sources/1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330').read_text())
    eps = config['text_config']['rms_norm_eps']
    assert eps == 1e-6
    sets, hashes, sources = {}, {}, dict(protocol['source_sha256'])
    for mode in ('actor', 'native'):
        path = job/'worker'/(mode+'-body.safetensors')
        sources[str(path)] = sha(path)
        sets[mode], hashes[mode] = {}, {}
        for suffix in ('X', 'W', 'Y'):
            sets[mode][suffix], hashes[mode][suffix] = tensor(path, 'layer0.input_norm.'+suffix)
    for suffix in ('X', 'W'):
        assert np.array_equal(sets['actor'][suffix], sets['native'][suffix])
    x, w = decoded(sets['actor']['X']), decoded(sets['actor']['W'])
    assert x.shape == (123, 1536) and w.shape == (1536,)
    mean_squared = np.mean(x*x, axis=-1, keepdims=True)
    normalized = x/np.sqrt(mean_squared+eps)
    ideal = normalized*w
    rne = rounded(ideal)
    lower, upper = bracketing(ideal)
    half_step = (GRID[upper]-GRID[lower])/2
    budget = half_step+32*2**-24*np.abs(ideal)+1e-7
    mismatch = np.argwhere(sets['actor']['Y'] != sets['native']['Y'])
    coordinates = []
    for token, dim in mismatch:
        t, d = int(token), int(dim)
        a, n = decoded(sets['actor']['Y'][t,d]).item(), decoded(sets['native']['Y'][t,d]).item()
        midpoint = (a+n)/2
        scalar_mean = math.fsum(float(v)*float(v) for v in x[t])/x.shape[1]
        scalar_ideal = float(x[t,d])*math.pow(scalar_mean+eps, -.5)*float(w[d])
        assert abs(scalar_ideal-ideal[t,d]) <= 8*np.finfo(np.float64).eps*max(1, abs(scalar_ideal))
        coordinates.append({'token':t, 'dim':d, 'X':float(x[t,d]), 'W':float(w[d]),
            'row_mean_squared_FP64':float(mean_squared[t,0]), 'independent_fsum_ideal':scalar_ideal,
            'ideal_FP64':float(ideal[t,d]), 'ideal_RNE':decoded(rne[t,d]).item(), 'actor':a, 'native':n,
            'actor_abs_error':abs(a-ideal[t,d]), 'native_abs_error':abs(n-ideal[t,d]),
            'BF16_neighbor_midpoint':midpoint, 'ideal_minus_midpoint':float(ideal[t,d]-midpoint),
            'midpoint_margin_relative':float(abs(ideal[t,d]-midpoint)/abs(ideal[t,d])),
            'half_step':float(half_step[t,d]), 'diagnostic_budget':float(budget[t,d]),
            'FP32_relative_slack_absolute':float(32*2**-24*abs(ideal[t,d]))})
    # A deliberate cast-order alternative is diagnostic only: the old capture
    # does not record actual IR kernel dispatch or any normalized intermediate.
    pre_weight_cast = rounded(decoded(rounded(normalized))*w)
    source_paths = (job/'job.json', job/'receipt.json', job/'worker/actor-body-witness.json',
                    job/'worker/native-body.json', job/'body-head-localization-readout-v3.json', PREREGISTRATION, Path(__file__))
    sources.update({str(p):sha(p) for p in source_paths})
    for path, digest in manifest['source_sha256'].items():
        if digest in protocol['source_sha256'].values():
            assert sha(job/'sources'/digest) == digest
    witness = json.loads((job/'worker/actor-body-witness.json').read_text())
    record = {r['name']:r for r in witness['records']}
    assert all(record['layer0.input_norm.'+key]['sha256'] == digest for key,digest in hashes['actor'].items())
    report = {'schema':'e2b_first_norm_fp64_readout_v1', 'status':'SCOPED_REFERENCE_ASSESSMENT_COMPLETE',
        'preregistration':{'path':str(PREREGISTRATION),'sha256':sha(PREREGISTRATION)}, 'self_checks':checks,
        'common_X_W_raw_exact':True, 'raw_tensor_SHA256':hashes, 'shape':list(x.shape), 'eps':eps,
        'contract':protocol['contract'], 'actor_native_unequal_elements':len(coordinates), 'disputed_coordinates':coordinates,
        'full_outputs':{mode:measures(sets[mode]['Y'], ideal, rne, budget) for mode in sets},
        'disputed_row':{mode:measures(sets[mode]['Y'][101], ideal[101], rne[101], budget[101]) for mode in sets},
        'pre_weight_BF16_cast_alternative':{mode:int(np.count_nonzero(sets[mode]['Y'] != pre_weight_cast)) for mode in sets},
        'actual_dispatch_or_intermediate_cast_captured':False, 'source_sha256':sources,
        'CPU_resource':{'affinity':sorted(os.sched_getaffinity(0)), 'wall_seconds':time.monotonic()-began,
                        'peak_RSS_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'address_space_cap_bytes':2**30},
        'CUDA_GPU_HTTP_Docker_model_actions':False, 'full_density_or_GRPO_qualification':False, 'training_quality_qualified':False}
    with Path(output).open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False);stream.write('\n')
    print(json.dumps({'full_outputs':report['full_outputs'], 'coordinates':coordinates, 'CPU_resource':report['CPU_resource']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
