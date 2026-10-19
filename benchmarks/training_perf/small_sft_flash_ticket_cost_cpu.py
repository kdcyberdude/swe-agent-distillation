"""Ideal unit-cost model of persistent key-job admission, excluding memory costs."""
import argparse
import heapq
import json
from pathlib import Path

import small_sft_flash_coloring_cpu as geometry
import small_sft_flash_ticket_cpu as progress


def model(length, residents, order):
    groups = geometry.writers(length)
    blocks = (length+31)//32
    work = [[] for _ in range(blocks)]
    for query, writers in enumerate(groups):
        for block in writers:
            work[block].append(query)
    work = [list(reversed(queries)) for queries in work]
    tickets = [[writers[0] for writers in groups] for _ in range(8)]
    def decode(job):
        if order == 'head_major':
            return divmod(job, blocks)
        block, head = divmod(job, 8)
        return head, block
    total = 8*blocks
    next_job = min(total, residents)
    positions = {job:0 for job in range(next_job)}
    events = [(1, job) for job in positions]
    heapq.heapify(events)
    waiting = {}
    commits = 0
    time = 0
    while events:
        time, job = heapq.heappop(events)
        head, block = decode(job)
        query = work[block][positions[job]]
        assert tickets[head][query] <= block
        if tickets[head][query] != block:
            waiting[head, query, block] = job
            continue
        # A completed compute may release a chain of already-computed commits.
        ready = [job]
        while ready:
            job = ready.pop()
            head, block = decode(job)
            query = work[block][positions[job]]
            assert tickets[head][query] == block
            tickets[head][query] += 1
            commits += 1
            wake = waiting.pop((head, query, block+1), None)
            if wake is not None:
                ready.append(wake)
            positions[job] += 1
            if positions[job] == len(work[block]):
                del positions[job]
                if next_job < total:
                    positions[next_job] = 0
                    heapq.heappush(events, (time+1, next_job))
                    next_job += 1
            else:
                heapq.heappush(events, (time+1, job))
    assert not positions and not waiting and next_job == total
    assert commits == 8*sum(map(len, groups))
    return dict(tokens=length, residents=residents, order=order,
                unit_compute_makespan=time, ideal_compute_floor=commits/residents,
                ratio_to_ideal_floor=time/(commits/residents))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proofs = [progress.simulate(length, residents, policy, order)
              for length in (33, 65, 513, 1025, *geometry.TOKENS)
              for residents in ((1, 2, 16, 128) if length <= 1025 else (128, 170))
              for policy in ('oldest', 'newest', 'random')
              for order in ('head_major', 'key_major')]
    rows = [model(length, residents, order) for length in (2048, 8192, *geometry.TOKENS)
            for residents in (128, 170) for order in ('head_major', 'key_major')]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'result.json').write_text(json.dumps(dict(passed=True, proofs=proofs, rows=rows,
        scope='Ideal one-time-unit native query-tile compute before ticket wait; '
              'zero-cost atomic commit, queue and publication, fixed resident capacity. '
              'A scheduling model only, not a GPU speed or occupancy estimate.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
