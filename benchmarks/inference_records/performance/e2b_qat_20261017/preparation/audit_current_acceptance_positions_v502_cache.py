"""Read native cumulative draft-position counters; never credit them as useful work."""
import hashlib
import json
from pathlib import Path
import re
import resource
import signal

BASE = Path(__file__).resolve().parent
PREP = BASE/'native_P16384_nsys5_fd_v546'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    signal.alarm(30)
    resource.setrlimit(resource.RLIMIT_AS, (256*2**20, 256*2**20))
    inputs = json.loads((PREP/'closed_profile_inputs_v502_cache.json').read_text())
    run = Path(inputs['database']).parents[1]
    window_path = run/'performance/window.json'
    window = json.loads(window_path.read_text())
    begin, end = window['start_monotonic'], window['end_monotonic']
    path = run/'performance/server_metrics.jsonl'
    first, last, previous = {}, {}, {}
    first_at = last_at = None
    samples = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            now = row['after']['monotonic_ns']/1e9
            if not begin <= now <= end or 'metrics' not in row:
                continue
            samples += 1
            first_at = now if first_at is None else first_at
            last_at = now
            for original, value in row['metrics'].items():
                key = original.replace(chr(92), '')
                if not key.startswith('vllm:spec_decode_'):
                    continue
                assert value >= previous.get(key, 0), 'Native cumulative counter reset'
                first.setdefault(key, value)
                previous[key] = last[key] = value
    assert samples >= 2
    deltas = {key:last[key]-value for key,value in first.items()}
    rows = []
    for rank in range(6):
        def counter(name, position=None):
            found = [value for key,value in deltas.items()
                     if key.startswith('vllm:spec_decode_'+name+'{')
                     and f'engine="{rank}"' in key
                     and (position is None or f'position="{position}"' in key)]
            assert len(found) == 1, (rank, name, position)
            return found[0]
        drafts = counter('num_drafts_total')
        proposed = counter('num_draft_tokens_total')
        accepted = counter('num_accepted_tokens_total')
        positions = [counter('num_accepted_tokens_per_pos_total', position) for position in range(4)]
        assert drafts > 0 and proposed == 4*drafts and sum(positions) == accepted
        assert drafts >= positions[0] >= positions[1] >= positions[2] >= positions[3] >= 0
        rows.append(dict(rank=rank, native_draft_attempts=drafts,
            proposed_tokens=proposed, raw_accepted_tokens=accepted,
            accepted_by_position=positions,
            accepted_by_position_per_draft_attempt=[value/drafts for value in positions],
            raw_one_plus_accepted_per_attempt=1+accepted/drafts,
            raw_one_plus_first_two_per_attempt=1+sum(positions[:2])/drafts,
            last_two_share_of_raw_one_plus_accepted=sum(positions[2:])/(drafts+accepted)))
    result = dict(passed=True, samples=samples,
        interior_sample_seconds=last_at-first_at,
        boundary_gaps_seconds=[first_at-begin,end-last_at], per_rank=rows,
        source_sha256={str(p):sha(p) for p in (Path(__file__), path, window_path,
            PREP/'closed_profile_inputs_v502_cache.json')},
        scope='Native cumulative counter differences between interior scrapes. Position counts '
              'precede EOS/length/cancellation trimming and are not committed outputs or useful '
              'FLOPs/MFU. First-two totals are a conditional subset of the observed four-draft '
              'attempts, not an actual two-draft run or throughput/quality forecast. A depth change '
              'alters assistant cost, target batches, sampling histories and trajectories. No '
              'new depth, quality margin, runtime setting or GPU job is admitted.')
    with (PREP/'acceptance_positions_preview_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps([dict(rank=row['rank'], position_rates=row['accepted_by_position_per_draft_attempt'],
        last_two_share=row['last_two_share_of_raw_one_plus_accepted']) for row in rows], indent=2))
