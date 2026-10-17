"""Actual four-position MTP work from two retained Prometheus scrapes."""
import math
import re


def work(before,after):
    if any(k.startswith('vllm:spec_decode_') and '_total{' in k and k not in after for k in before):
        raise ValueError('A previously recorded MTP counter disappeared')
    def delta(key):
        a,b=before.get(key,0),after[key]
        if not all(math.isfinite(v) and v>=0 and float(v).is_integer() for v in (a,b)) or b<a:
            raise ValueError('Require finite cumulative integer MTP counters without reset')
        return int(b-a)
    def scalar(name):
        keys=[k for k in after if k.startswith('vllm:'+name+'_total{')]
        if not keys:raise ValueError('Missing actual MTP counter: '+name)
        return sum(delta(k) for k in keys)
    drafts=scalar('spec_decode_num_drafts');tokens=scalar('spec_decode_num_draft_tokens')
    accepted=scalar('spec_decode_num_accepted_tokens');positions={}
    for key in after:
        if not key.startswith('vllm:spec_decode_num_accepted_tokens_per_pos_total{'):continue
        match=re.search(r'position="(\d+)"',key)
        if match is None:raise ValueError('Missing actual MTP position label')
        position=int(match.group(1));positions[position]=positions.get(position,0)+delta(key)
    if positions.keys()!=set(range(4)) or not 0<drafts<=tokens<=4*drafts:
        raise ValueError('Require positive four-position MTP proposal work')
    counts=[positions[i] for i in range(4)]
    if (sum(counts)!=accepted or not 0<=accepted<=tokens or counts[0]>drafts or
            any(a<b for a,b in zip(counts,counts[1:]))):
        raise ValueError('Inconsistent accepted MTP counts or positions')
    return dict(draft_iterations=drafts,draft_tokens=tokens,accepted_tokens=accepted,accepted_per_position=counts)
