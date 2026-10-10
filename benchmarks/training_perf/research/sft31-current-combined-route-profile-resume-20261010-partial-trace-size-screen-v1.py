"""One-pass size/category screen of ONE failed native partial trace; no attribution."""
import codecs
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import stat
import sys
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'sft31-current-combined-route-profile-resume-20261010-'
COST_PATH = H / (PREFIX + 'partial-trace-size-screen-v1-cost.json')
TRACE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_combined_route_profile_original6_resume_20261010_v4/worker/candidate/combined-route-profile/rank0/Adam1.trace.json.tmp'
JOB = TRACE.parents[4]
CHUNK = 131072
metadata_bytes = 0
metadata_pins = {}
trace_opens = 0
started = time.monotonic()
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (55, 55))
sys.dont_write_bytecode = True

def require(value, message):
    if not value:
        raise ValueError(message)

def read_metadata(path):
    global metadata_bytes
    path = Path(path)
    size = path.stat().st_size
    require(size <= 1 << 20, 'Metadata single-file oneMiB cap before read')
    require(metadata_bytes + size <= 8 << 20, 'EightMiB metadata budget before read')
    data = path.read_bytes()
    metadata_bytes += len(data)
    metadata_pins[str(path)] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    return json.loads(data) if path.suffix == '.json' else data.decode()

require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45 and empty CUDA')
require(all(os.environ.get(name) == '1' for name in
    ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')), 'One math thread')
require(COST_PATH.stat().st_mode & 0o222 == 0, 'Cost frozen before any trace read')
cost = read_metadata(COST_PATH)
require(str(TRACE) == cost['raw_input_path'] and cost['raw_reads_allowed'] == 1, 'Exact sole raw input')
allowed_metadata = {COST_PATH, Path(__file__).resolve(), JOB / 'receipt.json',
    H / (PREFIX + 'admitted-integration-v4.json'), H / (PREFIX + 'queue-manifest-integration-v4.json')}
allowed_metadata.update(JOB / 'worker/candidate' / f'rank{rank}.sparse-calibration-ledger.json' for rank in range(6))
def audit(event, args):
    global trace_opens
    if event in ('os.rename', 'os.remove', 'os.mkdir', 'os.rmdir'):
        raise AssertionError('No file mutation in retained-trace screen')
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    mode, flags = args[1:3]
    writing = (isinstance(mode, str) and any(char in mode for char in 'wax+')) or (
        isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    require(not writing, 'No writes during one-pass screen')
    if path == TRACE:
        trace_opens += 1
        require(trace_opens == 1, 'One raw input open only')
    elif path.is_relative_to(ROOT):
        require(path in allowed_metadata, 'No other project/runtime/archive/tensor/trace read')
sys.addaudithook(audit)
read_metadata(Path(__file__).resolve())
receipt = read_metadata(JOB / 'receipt.json')
AP = read_metadata(H / (PREFIX + 'admitted-integration-v4.json'))
MF = read_metadata(H / (PREFIX + 'queue-manifest-integration-v4.json'))
require(receipt['exit_code'] == 1, 'Failed actual C0 remains failed; queue completion reason does not imply exit0')
require(AP['job_label'] == MF['label'] == JOB.name, 'Exact same admitted failed V4 job')
calibrations = []
for rank in range(6):
    record = read_metadata(JOB / 'worker/candidate' / f'rank{rank}.sparse-calibration-ledger.json')
    require(record['passed'] is True and record['rank'] == rank and 0 < record['trace_bytes'] <= 256 * 1024,
        'Producer tiny-calibration metadata only')
    calibrations.append(dict(rank=rank, passed=True, producer_trace_bytes=record['trace_bytes']))
before = TRACE.stat(follow_symlinks=False)
require(stat.S_ISREG(before.st_mode) and before.st_size == cost['expected_raw_bytes']
    and before.st_size <= cost['raw_logical_bytes_cap'], 'Exact stable regular bounded partial file before read')
decoder = json.JSONDecoder()
utf8 = codecs.getincrementaldecoder('utf-8')()
sha = hashlib.sha256()
raw_bytes = 0
buffer = ''
position_bytes = 0
state = 'prefix'
prefix_keys = []
prefix_bytes = 0
suffix = ''
parse_error = None
array_closed = False
event_count = 0
event_bytes = 0
first_events = []
last_events = deque(maxlen=8)
categories = {}
phase_counts = Counter()
families = Counter()
family_overflow_events = 0
max_pending_bytes = 0
name_lengths = dict(total_chars=0, total_UTF8_bytes=0, minimum_chars=None, maximum_chars=0)
chunks = 0
def event_stats(event, raw_event, start_byte):
    global event_count, event_bytes, family_overflow_events
    require(type(event) is dict, 'Chrome traceEvents object')
    encoded = raw_event.encode()
    size = len(encoded)
    event_count += 1
    event_bytes += size
    cat = str(event.get('cat', '<missing>'))
    require(len(categories) < 128 or cat in categories, 'Bounded category dictionary')
    row = categories.setdefault(cat, dict(events=0, encoded_bytes=0, name_chars=0,
        name_UTF8_bytes=0, maximum_name_chars=0, maximum_event_bytes=0,
        minimum_event_bytes=None, first_ordinal=event_count, last_ordinal=event_count, name_samples=[]))
    name = str(event.get('name', '<missing>'))
    nchars, nbytes = len(name), len(name.encode())
    row['events'] += 1; row['encoded_bytes'] += size
    row['name_chars'] += nchars; row['name_UTF8_bytes'] += nbytes
    row['maximum_name_chars'] = max(row['maximum_name_chars'], nchars)
    row['maximum_event_bytes'] = max(row['maximum_event_bytes'], size)
    row['minimum_event_bytes'] = size if row['minimum_event_bytes'] is None else min(row['minimum_event_bytes'], size)
    row['last_ordinal'] = event_count
    if len(row['name_samples']) < 5 and name[:256] not in row['name_samples']:
        row['name_samples'].append(name[:256])
    phase_counts[str(event.get('ph', '<missing>'))] += 1
    family = re.sub(r'/[0-9]+$', '/{ordinal}', name)
    family = re.sub(r'window[0-9]+', 'window{index}', family)
    if family in families or len(families) < 4096:
        families[family] += 1
    else:
        family_overflow_events += 1
    name_lengths['total_chars'] += nchars; name_lengths['total_UTF8_bytes'] += nbytes
    name_lengths['minimum_chars'] = nchars if name_lengths['minimum_chars'] is None else min(name_lengths['minimum_chars'], nchars)
    name_lengths['maximum_chars'] = max(name_lengths['maximum_chars'], nchars)
    sample = dict(ordinal=event_count, category=cat, name=name[:256], phase=event.get('ph'),
        byte_start=start_byte, encoded_bytes=size)
    if len(first_events) < 8: first_events.append(sample)
    last_events.append(sample)

def consume():
    global buffer, position_bytes, state, prefix_keys, prefix_bytes, suffix, parse_error, array_closed, max_pending_bytes
    if state == 'stopped': return
    if state == 'prefix':
        match = re.search(r'"traceEvents"\s*:\s*\[', buffer)
        if match is None:
            if len(buffer.encode()) > 1 << 20:
                parse_error = dict(reason='traceEvents prefix exceeded oneMiB'); state = 'stopped'; buffer = ''
            return
        prefix = buffer[:match.end()]
        # Validate the containing header while replacing only the not-yet-read array.
        header = json.loads(prefix[:-1] + '[]}')
        require(type(header) is dict and header['traceEvents'] == [], 'Top-level traceEvents array')
        prefix_keys = sorted(header)
        prefix_bytes = len(prefix.encode())
        position_bytes += prefix_bytes
        buffer = buffer[match.end():]; state = 'events'
    if state == 'suffix':
        if len((suffix + buffer).encode()) <= 1 << 20: suffix += buffer
        else: parse_error = dict(reason='Post-array metadata exceeded bounded suffix'); state = 'stopped'
        buffer = ''; return
    pos = 0
    while state == 'events':
        start = pos
        while pos < len(buffer) and buffer[pos] in ' \t\r\n,': pos += 1
        position_bytes += len(buffer[start:pos].encode())
        if pos == len(buffer): break
        if buffer[pos] == ']':
            position_bytes += 1; pos += 1; array_closed = True; state = 'suffix'; break
        try:
            event, end = decoder.raw_decode(buffer, pos)
        except json.JSONDecodeError:
            break
        raw_event = buffer[pos:end]
        event_stats(event, raw_event, position_bytes)
        position_bytes += len(raw_event.encode()); pos = end
    buffer = buffer[pos:]
    max_pending_bytes = max(max_pending_bytes, len(buffer.encode()))
    if state == 'events' and len(buffer.encode()) > 1 << 20:
        parse_error = dict(reason='Incomplete/malformed event exceeded oneMiB pending buffer', byte_start=position_bytes)
        state = 'stopped'; buffer = ''
    if state == 'suffix':
        suffix += buffer; buffer = ''

fd = os.open(TRACE, os.O_RDONLY | os.O_NOFOLLOW)
with os.fdopen(fd, 'rb') as stream:
    while True:
        chunk = stream.read(CHUNK)
        if not chunk: break
        raw_bytes += len(chunk); chunks += 1
        require(raw_bytes <= cost['raw_logical_bytes_cap'], 'Raw72MiB limit on same stream')
        sha.update(chunk)
        if state != 'stopped':
            buffer += utf8.decode(chunk)
            consume()
try:
    buffer += utf8.decode(b'', final=True)
except UnicodeDecodeError as error:
    parse_error = dict(reason='Incomplete UTF8 tail', message=str(error))
consume()
after = TRACE.stat(follow_symlinks=False)
identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
require(identity(before) == identity(after) and raw_bytes == before.st_size and trace_opens == 1,
    'One full read; retained partial bytes/stat intact')
require(raw_bytes + metadata_bytes <= cost['total_logical_bytes_cap'], 'Combined80MiB limit')
if not array_closed and parse_error is None:
    try: decoder.raw_decode(buffer)
    except json.JSONDecodeError as error:
        parse_error = dict(reason='Truncated/incomplete array or event tail', message=error.msg,
            tail_characters=len(buffer), tail_UTF8_bytes=len(buffer.encode()), byte_start=position_bytes,
            JSON_error_char_position=error.pos)
    else:
        parse_error = dict(reason='Trace array not closed')
ordered = sorted(categories.items(), key=lambda item: item[1]['encoded_bytes'], reverse=True)
for cat, row in ordered:
    row['fraction_of_complete_event_bytes'] = row['encoded_bytes'] / event_bytes if event_bytes else None
    row['fraction_of_full_partial_file_bytes'] = row['encoded_bytes'] / raw_bytes
    row['average_event_bytes'] = row['encoded_bytes'] / row['events']
    row['average_name_chars'] = row['name_chars'] / row['events']
require(event_count > 0 and sum(r['events'] for r in categories.values()) == event_count
    and sum(r['encoded_bytes'] for r in categories.values()) == event_bytes, 'Complete parsed category accounting')
elapsed = time.monotonic() - started
require(elapsed <= 60, 'Wall60s limit')
out = dict(schema='combined_profile_failed_partial_trace_size_screen_v1', passed=True, size_category_screen_only=True,
    input=dict(path=str(TRACE), bytes=raw_bytes, sha256=sha.hexdigest(),
        stat=dict(st_dev=before.st_dev, st_ino=before.st_ino, st_size=before.st_size, st_mtime_ns=before.st_mtime_ns),
        one_open=True, full_stream_reads=1, preserved_stat_identity=True,
        native64MiB_overshoot_bytes=raw_bytes-64*2**20),
    parse=dict(traceEvents_array_closed=array_closed, complete_trace=False, malformed_or_incomplete=True,
        error=parse_error, prefix_keys=prefix_keys, prefix_encoded_bytes=prefix_bytes,
        complete_events=event_count, complete_event_encoded_bytes=event_bytes,
        non_event_or_unparsed_bytes=raw_bytes-event_bytes, maximum_pending_UTF8_bytes=max_pending_bytes,
        parser_policy='Count complete original event objects only; no recovery or invented tail. SHA covers full retained input in the same sole stream.'),
    categories=dict(ordered), event_phase_counts=dict(phase_counts),
    name_lengths={**name_lengths, 'average_chars':name_lengths['total_chars']/event_count,
        'average_UTF8_bytes':name_lengths['total_UTF8_bytes']/event_count},
    name_families=dict(normalization='Only terminal /decimal ordinal and window decimal are normalized; no durations/causal classifications.',
        tracked_families=len(families), overflow_events=family_overflow_events,
        top25=[dict(name=name[:256],events=n) for name,n in families.most_common(25)]),
    order_evidence=dict(first_complete_events=first_events,last_complete_events=list(last_events)),
    metadata_pins=metadata_pins,C0=dict(exit_code=receipt['exit_code'],reason=receipt['reason'],wall_seconds=receipt['wall_seconds']),
    producer_sparse_calibration_metadata=calibrations,
    qualification='Failed C0/incomplete trace. No source/runtime closure, full-update or collective attribution, raw CUDA correlation, inferred MFU, numerical, fit, performance or quality promotion.',
    resources=dict(CPU=45,CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_limit_bytes=1<<30,wall_limit_seconds=60,
        wall_seconds=elapsed,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        raw_stream_bytes=raw_bytes,source_metadata_bytes=metadata_bytes,total_logical_bytes=raw_bytes+metadata_bytes,
        read_chunks=chunks,raw_stream_chunk_bytes=CHUNK),
    framework_imports=0,GPU_calls=0,other_raw_trace_bytes=0,model_tensor_payload_bytes=0,
    source_archive_bytes=0,training_runs=0,queue_mutations=0,producer_artifact_mutations=0,
    verified_utc=datetime.now(timezone.utc).isoformat())
print(json.dumps(out,sort_keys=True))
