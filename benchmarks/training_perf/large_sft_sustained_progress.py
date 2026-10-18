"""Control-only agreement on a complete common post-warmup600-second interval."""
import math

MAX_UPDATES=20


def common_interval(records):
    assert len(records)==6 and {row['rank'] for row in records}==set(range(6))
    repetition=records[0]['repetition']
    assert type(repetition) is int and 1<=repetition<=MAX_UPDATES
    for row in records:
        assert type(row['rank']) is int and row['repetition']==repetition,'Ranks must agree on the completed update'
        first,last=row['first_update_start'],row['completed_update_stop']
        assert math.isfinite(first) and math.isfinite(last) and 0<=first<last
    first=max(row['first_update_start'] for row in records)
    last=min(row['completed_update_stop'] for row in records)
    assert first<last,'Rank training intervals do not overlap'
    return dict(repetition=repetition,start_monotonic_seconds=first,stop_monotonic_seconds=last,
        common_postwarm_seconds=last-first,all6_cover_same600_seconds=last-first>=600)


def completed_update(scope):
    """All ranks call after the existing update CUDA sync and row append.

    This only gathers clock metadata; it neither reads nor modifies gradients.
    The caller must still close observers/owners and audit actual useful work,
    counters, board energy and quality before claiming sustained MFU.
    """
    repetition=scope['repetition'];assert 1<=repetition<=MAX_UPDATES
    rows=scope['rows'];assert len(rows)==repetition+1 and not rows[1]['warmup']
    assert rows[-1]['repetition']==repetition and rows[0]['warmup']
    local=dict(rank=scope['rank'],repetition=repetition,
        first_update_start=rows[1]['start_monotonic_seconds'],completed_update_stop=rows[-1]['stop_monotonic_seconds'])
    gathered=[None]*6;scope['dist'].all_gather_object(gathered,local)
    proof=common_interval(gathered)
    history=scope['report'].setdefault('sustained_common_coverage',[])
    assert len(history)==repetition-1
    if history:
        assert proof['start_monotonic_seconds']==history[-1]['start_monotonic_seconds'],'Measured ingress changed'
        assert proof['stop_monotonic_seconds']>history[-1]['stop_monotonic_seconds'],'Completed interval did not advance'
    history.append(proof)
    assert repetition<MAX_UPDATES or proof['all6_cover_same600_seconds'],'Declared20-update bound did not reach600seconds'
    return proof['all6_cover_same600_seconds']
