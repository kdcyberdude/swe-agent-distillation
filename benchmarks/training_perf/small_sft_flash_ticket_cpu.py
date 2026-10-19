"""Check progress and exact write ordering for a monotonic persistent key queue."""
import argparse
import heapq
import json
from pathlib import Path
import random

import small_sft_flash_coloring_cpu as geometry


def simulate(length, residents, policy, order='head_major'):
    groups = geometry.writers(length)
    blocks = (length + 31)//32
    work = [[] for _ in range(blocks)]
    for query, writers in enumerate(groups):
        assert writers == list(range(max(0, 2*query-16), min(blocks, 2*query+2)))
        for block in writers:
            work[block].append(query)
    work = [list(reversed(queries)) for queries in work]
    tickets = [[writers[0] for writers in groups] for _ in range(8)]
    total = 8*blocks
    next_job = min(residents, total)
    active = {job:0 for job in range(next_job)}
    ready, ready_ids, waiting, complete = [], set(), {}, set()
    generator = random.Random(20261019)
    def decode(job):
        if order == 'head_major':
            return divmod(job, blocks)
        block, head = divmod(job, 8)
        return head, block
    def push(job):
        priority = job if policy == 'oldest' else -job if policy == 'newest' else generator.random()
        heapq.heappush(ready, (priority, job))
        assert job not in ready_ids
        ready_ids.add(job)
    def bind(job):
        head, block = decode(job)
        query = work[block][active[job]]
        assert tickets[head][query] <= block
        if tickets[head][query] == block:
            push(job)
        else:
            key = (head, query, block)
            assert key not in waiting
            waiting[key] = job
    for job in active:
        bind(job)
    actions, frontier = 0, 0
    while active:
        # Every earlier queue ID has already completed. Therefore the oldest
        # unfinished resident cannot wait for an unassigned predecessor.
        assert frontier in active and frontier in ready_ids and ready
        _, job = heapq.heappop(ready)
        ready_ids.remove(job)
        head, block = decode(job)
        query = work[block][active[job]]
        assert tickets[head][query] == block
        tickets[head][query] += 1
        actions += 1
        wake = waiting.pop((head, query, block+1), None)
        if wake is not None:
            push(wake)
        active[job] += 1
        if active[job] == len(work[block]):
            del active[job]
            assert job not in complete
            complete.add(job)
            while frontier in complete:
                frontier += 1
            if next_job < total:
                active[next_job] = 0
                bind(next_job)
                next_job += 1
        else:
            bind(job)
    assert next_job == len(complete) == total and frontier == total
    assert not ready_ids and not ready and not waiting
    assert actions == 8*sum(map(len, groups))
    assert all(ticket == writers[-1]+1 for row in tickets for ticket, writers in zip(row, groups))
    return dict(tokens=length, resident_CTAs=residents, policy=policy, order=order, jobs=total,
                query_tile_commits=actions, all_native_blocks_once=True,
                all_query_tile_key_orders_exact=True, oldest_unfinished_always_ready=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for length in (33, 65, 513, 1025, *geometry.TOKENS):
        capacities = (1, 2, 16, 128) if length <= 1025 else (128, 170)
        for residents in capacities:
            for policy in ('oldest', 'newest', 'random'):
                for order in ('head_major', 'key_major'):
                    rows.append(simulate(length, residents, policy, order))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'result.json').write_text(json.dumps(dict(passed=True, rows=rows,
        contract='Resident CTAs acquire globally increasing queue IDs in head-major or '
                 'key-major order, both monotonic within each head. '
                 'Each retains the native descending query-tile loop. Per-head/query-tile '
                 'ticket starts at max(0,2*m-16), allows only the matching key block to '
                 'commit all dQ writes, then advances by one. The oldest unfinished job '
                 'has no unfinished predecessor, so some resident always can progress.',
        scope='CPU finite scheduling/order proof only; no CUDA implementation, floating-point '
              'repeatability or speed claim. A GPU implementation still needs device-scope '
              'release/acquire publication after all CTA atomic writes, uniform block '
              'barriers, bounded error handling, and original numerical/resource/cost gates.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
