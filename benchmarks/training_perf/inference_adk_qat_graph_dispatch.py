"""Observe native graph dispatch without changing its inputs or returned objects."""
from collections import Counter
from functools import wraps


def observe(dispatcher):
    native = dispatcher.dispatch
    native_replay = dispatcher.run_fullgraph
    counts, replays, policy = Counter(), Counter(), {}

    @wraps(native)
    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, *args, **kwargs):
        result = native(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, *args, **kwargs)
        max_query_len = kwargs.get('max_query_len', args[0] if args else None)
        counts[(result.cg_mode.name, num_tokens, uniform_token_count == self.decode_query_len,
                result.num_tokens, result.num_reqs, result.uniform_token_count, num_reqs,
                max_query_len, result.max_query_len)] += 1
        policy.update(getattr(self, '_mixed_full_policy', dict(enabled=False)))
        return result

    dispatcher.dispatch = dispatch

    @wraps(native_replay)
    def replay(self, descriptor):
        result = native_replay(self, descriptor)
        replays[(descriptor.num_tokens, descriptor.num_reqs, descriptor.uniform_token_count,
                 descriptor.max_query_len)] += 1
        return result

    dispatcher.run_fullgraph = replay

    def report(reset=False):
        rows = [dict(mode=key[0], num_tokens=key[1], uniform_decode=key[2],
            padded_tokens=key[3], padded_requests=key[4], descriptor_uniform_token_count=key[5],
            requests=key[6], input_max_query_len=key[7], capture_max_query_len=key[8], calls=value)
            for key, value in counts.items()]
        result = dict(installed=dispatcher.dispatch is dispatch and dispatcher.run_fullgraph is replay,
            calls=sum(counts.values()), records=rows, native_full_replays=sum(replays.values()),
            replay_records=[dict(padded_tokens=k[0], padded_requests=k[1], uniform_token_count=k[2],
                                 max_query_len=k[3], calls=v)
                            for k, v in replays.items()], mixed_full_policy=dict(policy))
        if reset:
            counts.clear()
            replays.clear()
            policy.clear()
        return result

    return report
