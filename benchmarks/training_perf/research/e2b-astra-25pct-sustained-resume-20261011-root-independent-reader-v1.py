"""Bounded independent compact-metadata review; no tensor/framework access."""
import datetime
import hashlib
import json
import math
import resource
from pathlib import Path

resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
PREFIX = ROOT / 'benchmarks/training_perf/research/e2b-astra-25pct-sustained-resume-20261011'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_astra_sustained_432_resume_20261011_v1'
WORK = JOB / 'worker'
reads = []


def read(path, offset=0, length=None):
    size = path.stat().st_size
    if offset < 0:
        offset = max(0, size + offset)
    length = size - offset if length is None else min(length, size - offset)
    assert sum(x['bytes'] for x in reads) + length <= 32 * 2**20
    with path.open('rb') as stream:
        stream.seek(offset)
        raw = stream.read(length)
    reads.append(dict(path=str(path), offset=offset, bytes=len(raw), file_size=size,
                      slice_sha256=hashlib.sha256(raw).hexdigest()))
    return raw.decode()


def load(path):
    return json.loads(read(path))


def timestamp(value):
    return datetime.datetime.fromisoformat(value).timestamp()


receipt = load(JOB / 'receipt.json')
controller = load(WORK / 'sustained-controller.json')
plan = load(Path(str(PREFIX) + '-admitted-plan-v1.json'))
assert receipt['exit_code'] == controller['exit_code'] == 0
assert receipt['timed_out'] is controller['timed_out'] is False
assert controller['owned_process_group_closed'] is True
assert reads[-1]['slice_sha256'] == controller['plan_sha256']
head = read(WORK / 'result.json', length=16384)
header = json.loads(head.split('  "per_rank": [', 1)[0].rstrip().rstrip(',') + '\n}')
tail = read(WORK / 'result.json', offset=-16384)
loop = json.loads('{' + tail[tail.rindex('  "measured_loop": '):])['measured_loop']
assert header['world_size'] == 6 and header['uuids'] == plan['uuids']
assert header['model'] == 'e2b' and header['precision'] == 'BF16'
assert header['trajectory'] and header['full_adapter_export'] and not header['diagnostic_timing']
assert header['assignment'] == 'original' and header['campaign_mutations'] == 0
reports, summaries = [], []
for rank in range(6):
    report = load(WORK / f'rank{rank}.json')
    rows = report['rows']
    assert report['rank'] == rank and len(rows) == 433
    active = rank in (0, 1, 5)
    cap = (30 if active else 23) * 2**30
    cache_path = WORK / f'attention-av-cache-runtime-rank{rank}.json'
    if active:
        first = read(cache_path, length=2048)
        last = read(cache_path, offset=-2048)
        cache = json.loads(first.split('    "records": [', 1)[0] + '    "records": []' + last[last.rindex('    ],') + 5:])
    else:
        cache = load(cache_path)
    assert cache['completed'] and cache['candidate_active'] is active
    assert cache['configure_calls'] == 1 and cache['original_configure_restored'] and cache['NCCL_closed']
    assert cache['plan_sha256'] == controller['plan_sha256']
    assert cache['entry_sha256'] == controller['worker_sha256']
    assert 'GPU-' + cache['UUID'].removeprefix('GPU-') == plan['uuids'][rank]
    assert cache['peak_reserved_GPU_bytes'] <= cap
    totals = dict(saved_calls=0, reused_calls=0, saved_output_bytes=0, avoided_matrix_flops=0)
    for index, row in enumerate(rows):
        assert row['repetition'] == index and row['warmup'] is (index == 0)
        assert row['optimizer_step'] == max(1, index) and row['batch_index'] == max(0, index - 1) % 6
        assert row['batch_sha256'] == header['measurement_scope']['batch_sha256'][row['batch_index']]
        assert math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0
        assert math.isfinite(row['global_loss_contribution'])
        assert index < 2 or row['nonzero_lora_a_gradient_count'] == 50
        assert 0 < row['peak_allocated_bytes'] <= row['peak_reserved_bytes'] <= cap
        projections = {i: ['gate_proj', 'up_proj', 'down_proj'] if active or i < 15 or i % 2 == 0 else ['down_proj'] for i in range(35)}
        widths = [(6144 if i < 15 else 12288) if name != 'down_proj' else 1536 for i, pp in projections.items() for name in pp]
        tokens = row['input_tokens']
        expected = dict(saved_calls=len(widths), reused_calls=len(widths), saved_output_bytes=2*tokens*sum(widths),
                        avoided_matrix_flops=sum(2*tokens*1536*(6144 if i < 15 else 12288) for i, pp in projections.items() for _ in pp))
        assert row['checkpoint_cache_observation'] == expected
        for key, value in expected.items():
            totals[key] += value
    if active:
        counts = cache['attention_av_cache']['counts']
        assert counts['saved_calls'] == counts['reused_calls'] == 433 * 35
        assert counts['saved_output_bytes'] == sum(8*r['input_tokens']*2*(28*256+7*512) for r in rows)
        assert counts['avoided_matrix_flops'] == sum(2*8*r['input_tokens']**2*(28*256+7*512) for r in rows)
    else:
        assert cache['attention_av_cache'] is None
    state = load(WORK / f'rank{rank}.training-state.json')
    assert state['rank'] == rank and len(state['parameter_names']) == 100 and len(state['tensors']) == 400
    summaries.append(dict(rank=rank, updates=432, peak_reserved_GiB=max(r['peak_reserved_bytes'] for r in rows)/2**30,
                          cap_GiB=cap/2**30, mlp_totals=totals, av_counts=cache['attention_av_cache']['counts'] if active else None))
    reports.append(rows[1:])
flops = sum(r['useful_model_training_flops_estimate'] for rows in reports for r in rows)
tokens = sum(r['input_tokens'] for rows in reports for r in rows)
targets = sum(r['target_tokens'] for rows in reports for r in rows)
assert (flops, tokens, targets) == (182163126983196672, 19759680, 336888)
assert loop['updates'] == 432 and loop['useful_model_training_flops_estimate_total'] == flops
assert loop['input_tokens'] == tokens and loop['target_tokens'] == targets
duration = max(timestamp(rows[-1]['ended_utc']) - timestamp(rows[0]['started_utc']) for rows in reports)
assert abs(duration - loop['seconds']) < .01
mfu = 100 * flops / loop['seconds'] / 1124.1e12
assert abs(mfu - loop['estimated_mfu_pct_of_nominal_dense_bf16']) < 1e-10
step_joules = sum(r['energy']['joules'] for rows in reports for r in rows)
assert 0 < step_joules <= loop['joules']
windows = []
start = 0
while start < 432:
    end = start
    while end < 432:
        end += 1
        seconds = max(timestamp(rows[end-1]['ended_utc']) for rows in reports) - min(timestamp(rows[start]['started_utc']) for rows in reports)
        if seconds >= 60:
            break
    work = sum(r['useful_model_training_flops_estimate'] for rows in reports for r in rows[start:end])
    windows.append(dict(first_update=start+1, last_update=end, seconds=seconds,
                        useful_MFU_pct=100*work/seconds/1124.1e12,
                        sampled_step_joules=sum(r['energy']['joules'] for rows in reports for r in rows[start:end]),
                        complete_60s_window=seconds >= 60))
    start = end
output = dict(status='INDEPENDENT_COMPACT_METADATA_PASS_25PCT_THRESHOLD_FAIL_QUALITY_HELD',
              productive_seconds=loop['seconds'], independent_UTC_span_seconds=duration,
              useful_MFU_pct=mfu, fixed_denominator_TFLOPS=1124.1, updates=432,
              useful_flops=flops, input_tokens=tokens, target_tokens=targets,
              duration_600s_pass=loop['seconds'] >= 600, MFU_25pct_pass=mfu >= 25,
              loop_joules=loop['joules'], independently_summed_step_joules=step_joules,
              energy_inter_update_residual_joules=loop['joules']-step_joules,
              input_tokens_per_joule=tokens/loop['joules'], rank_summaries=summaries, windows=windows,
              receipt=receipt, controller=controller,
              holds=['Full AV record geometry not scanned: only exact count/byte/FLOP totals checked.',
                     'Same-loop board energy reported in result; per-rank whole-loop energy not independently extracted.',
                     'Closed source archive content and canonical root runtime gate require separate root verification.',
                     'No endpoint payload read; Adam432 endpoint scalars and all-rank finite/equality remain unverified.',
                     'No numerical or training-quality promotion; no inherited48 qualification.'],
              source_archive_entries=[p.name for p in (JOB/'sources').iterdir()],
              canonical_reader_admitted_exists=Path(str(PREFIX)+'-reader-admitted-v1.json').exists(),
              automatic_promotion=False, goal_complete=False, reads=reads,
              metadata_bytes_read=sum(x['bytes'] for x in reads), peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
destination = Path(str(PREFIX) + '-root-independent-reader-v1.json')
destination.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
print(json.dumps({k: output[k] for k in ('status','productive_seconds','useful_MFU_pct','loop_joules','metadata_bytes_read','peak_RSS_bytes')}))
